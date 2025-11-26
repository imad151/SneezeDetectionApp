import torch
import torchaudio.transforms as T
import pyaudio
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime



class AudioProcessor:
    def __init__(self, model_path, threshold=0.7, device='cuda'):
        """
        Initialize the AudioProcessor
        
        Args:
            model_path: Path to the .pth model file
            threshold: Detection threshold for model output
            device: Device to use ('cuda' or 'cpu')
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.threshold = threshold
        
        # Audio parameters
        self.sample_rate = 16000
        self.chunk_duration = 2.0  # seconds
        self.chunk_samples = int(self.sample_rate * self.chunk_duration)
        
        # Preprocessing parameters
        self.target_length = 31998
        self.n_fft = 512
        self.win_length = int(0.030 * self.sample_rate)
        self.hop_length = int(0.010 * self.sample_rate)
        self.n_mels = 40
        
        # Load model
        self.model = self._load_model(model_path)
        
        # PyAudio setup
        self.audio = pyaudio.PyAudio()
        self.stream = None
        
        # Detection tracking
        self.detections = []
        self.timestamps = []
        self.outputs = []
        
        # Plotting
        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        plt.ion()  # Interactive mode
        
        # Control flags
        self.is_running = False
        
    def _load_model(self, model_path):
        """Load the SneezeNet model from a .pth file"""
        from sneeze_net import SneezeNet  # Assuming SneezeNet is importable
        
        model = SneezeNet()
        model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=False)["model_state_dict"])
        model.to(self.device)
        model.eval()
        
        print(f"Model loaded successfully on {self.device}")
        return model
    
    def preprocess_audio(self, waveform):
        """
        Preprocess audio for model inference
        
        Args:
            waveform: Audio waveform tensor
            
        Returns:
            Log mel-spectrogram tensor
        """
        # Convert to tensor if numpy array
        if isinstance(waveform, np.ndarray):
            waveform = torch.from_numpy(waveform).float()
        
        # Add channel dimension if needed
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        waveform = waveform.to(self.device)
        
        # Pad or crop to target length
        current_length = waveform.shape[1]
        if current_length < self.target_length:
            padding = self.target_length - current_length
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        elif current_length > self.target_length:
            start = (current_length - self.target_length) // 2
            waveform = waveform[:, start:start + self.target_length]
        
        # Create mel-spectrogram
        mel_transform = T.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            window_fn=torch.hann_window,
            power=2.0,
            normalized=False
        ).to(self.device)
        
        mel_spec = mel_transform(waveform)
        
        # Convert to log amplitude
        log_mel_spec = torch.log(mel_spec + 1e-9)
        log_mel_spec = log_mel_spec.squeeze(0)  # Remove channel dimension
        
        return log_mel_spec
    
    def process_chunk(self, audio_chunk):
        """
        Process a single audio chunk through the model
        
        Args:
            audio_chunk: Raw audio data
            
        Returns:
            Model output value
        """
        # Convert bytes to numpy array
        audio_data = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32)
        audio_data = audio_data / 32768.0  # Normalize to [-1, 1]
        
        # Preprocess
        log_mel_spec = self.preprocess_audio(audio_data)
        
        # Add batch dimension: (1, 40, 200)
        model_input = log_mel_spec.unsqueeze(0)
        
        # Run inference
        with torch.no_grad():
            output = self.model(model_input)
            
        # Get scalar output (assuming binary classification)
        if output.dim() > 1:
            output = torch.sigmoid(output).squeeze().item()
        else:
            output = output.item()
        
        return output
    
    def update_plot(self):
        """Update the matplotlib plot with current data"""
        self.ax.clear()
        
        if len(self.timestamps) > 0:
            self.ax.plot(self.timestamps, self.outputs, 'b-', linewidth=2, label='Model Output')
            self.ax.axhline(y=self.threshold, color='r', linestyle='--', 
                           linewidth=2, label=f'Threshold ({self.threshold})')
            
            # Highlight detections
            detection_times = [self.timestamps[i] for i in range(len(self.outputs)) 
                             if self.outputs[i] > self.threshold]
            detection_values = [self.outputs[i] for i in range(len(self.outputs)) 
                               if self.outputs[i] > self.threshold]
            
            if detection_times:
                self.ax.scatter(detection_times, detection_values, color='red', 
                              s=100, zorder=5, label='Detections')
        
        self.ax.set_xlabel('Time (seconds)', fontsize=12)
        self.ax.set_ylabel('Model Output', fontsize=12)
        self.ax.set_title('Real-time Audio Detection', fontsize=14, fontweight='bold')
        self.ax.legend(loc='upper right')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_ylim(-0.1, 1.1)
        
        plt.tight_layout()
        plt.draw()
        plt.pause(0.001)
    
    def start(self):
        """Start audio processing"""
        self.is_running = True
        
        # Open audio stream
        self.stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_samples
        )
        
        print(f"Audio processing started. Listening...")
        print(f"Sample rate: {self.sample_rate} Hz")
        print(f"Chunk duration: {self.chunk_duration} seconds")
        print(f"Detection threshold: {self.threshold}")
        
        start_time = datetime.now()
        
        try:
            while self.is_running:
                # Read audio chunk (2 seconds)
                audio_chunk = self.stream.read(self.chunk_samples, 
                                              exception_on_overflow=False)
                
                # Process through model
                output = self.process_chunk(audio_chunk)
                
                # Calculate timestamp
                elapsed_time = (datetime.now() - start_time).total_seconds()
                
                # Store results
                self.timestamps.append(elapsed_time)
                self.outputs.append(output)
                
                # Check for detection
                if output > self.threshold:
                    self.detections.append({
                        'timestamp': elapsed_time,
                        'output': output
                    })
                    print(f"[DETECTION] Time: {elapsed_time:.2f}s, Output: {output:.4f}")
                else:
                    print(f"Time: {elapsed_time:.2f}s, Output: {output:.4f}")
                
                # Update plot
                self.update_plot()
                
        except KeyboardInterrupt:
            print("\nStopping audio processing...")
        finally:
            self.stop()
    
    def stop(self):
        """Stop audio processing and cleanup"""
        self.is_running = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        
        self.audio.terminate()
        
        print("\nAudio processing stopped.")
        print(f"Total detections: {len(self.detections)}")
        
        if self.detections:
            print("\nDetection summary:")
            for det in self.detections:
                print(f"  - Time: {det['timestamp']:.2f}s, Output: {det['output']:.4f}")
        
        plt.ioff()
        plt.show()
    
    def get_detections(self):
        """Return all detections"""
        return self.detections
    
    def save_plot(self, filename='audio_detections.png'):
        """Save the current plot to a file"""
        self.fig.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")


# Example usage
if __name__ == "__main__":
    # Initialize processor
    processor = AudioProcessor(
        model_path=r'C:\Users\imado\OneDrive\Desktop\SneezeApp\best_model (2).pth',
        threshold=0.8,
        device='cuda'
    )
    
    # Start processing (will run until Ctrl+C)
    processor.start()
    
    # Get detections after stopping
    detections = processor.get_detections()
    
    # Save plot
    processor.save_plot()