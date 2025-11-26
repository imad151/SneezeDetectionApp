import sys
import os
import time
import torch

from PyQt5.QtCore import *
from PyQt5 import QtWidgets, QtCore, uic
from PyQt5.QtWidgets import QMainWindow, QApplication
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from process_audio import AudioProcessor


class AudioProcessingThread(QThread):
    # Signals to communicate with main thread
    new_data = pyqtSignal(float, float, float)  # timestamp, output, inference_time
    
    def __init__(self, audio_processor):
        super().__init__()
        self.audio_processor = audio_processor
        self.is_running = True
        
    def run(self):
        """Run audio processing in this thread"""
        import pyaudio
        import numpy as np
        from datetime import datetime
        
        # Open audio stream
        self.audio_processor.stream = self.audio_processor.audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.audio_processor.sample_rate,
            input=True,
            frames_per_buffer=self.audio_processor.chunk_samples
        )
        
        print(f"Audio processing started")
        print(f"Sample rate: {self.audio_processor.sample_rate} Hz")
        print(f"Chunk duration: {self.audio_processor.chunk_duration} seconds")
        print(f"Detection threshold: {self.audio_processor.threshold}")
        
        start_time = datetime.now()
        
        try:
            while self.is_running:
                # Read audio chunk (2 seconds)
                audio_chunk = self.audio_processor.stream.read(
                    self.audio_processor.chunk_samples,
                    exception_on_overflow=False
                )
                
                # Time the inference
                inference_start = time.time()
                
                # Process through model
                output = self.audio_processor.process_chunk(audio_chunk)
                
                inference_time = time.time() - inference_start
                
                # Calculate timestamp
                elapsed_time = (datetime.now() - start_time).total_seconds()
                
                # Store results in audio processor
                self.audio_processor.timestamps.append(elapsed_time)
                self.audio_processor.outputs.append(output)
                
                # Emit signal to main thread
                self.new_data.emit(elapsed_time, output, inference_time)
                
                # Print inference time
                print(f"Time: {elapsed_time:.2f}s, Output: {output:.4f}, Inference: {inference_time*1000:.2f}ms")
                
        except Exception as e:
            print(f"Error in audio processing: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up audio resources"""
        if self.audio_processor.stream:
            self.audio_processor.stream.stop_stream()
            self.audio_processor.stream.close()
    
    def stop(self):
        """Stop the processing thread"""
        self.is_running = False


class MainWindow(QMainWindow):
    def __init__(self, model_path, threshold=0.7, device='cuda'):
        super(MainWindow, self).__init__()
        
        # Load UI file - find it in current directory
        ui_path = self.find_file('main_window.ui')
        if not ui_path:
            raise FileNotFoundError("Could not find main_window.ui in current directory")
        uic.loadUi(ui_path, self)
        
        # Store parameters
        self.model_path = model_path
        self.threshold = threshold
        self.device = device
        
        # Initialize sneeze counter
        self.sneeze_count = 0
        
        # Setup matplotlib figure for the graphics view
        self.figure = Figure(figsize=(10, 6))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        
        # Add canvas to QGraphicsView
        self.scene = QtWidgets.QGraphicsScene()
        self.scene.addWidget(self.canvas)
        self.SneezeGraphicsView.setScene(self.scene)
        
        # Initialize data storage
        self.timestamps = []
        self.outputs = []
        self.detections = []
        
        # Initialize audio processor (but don't start yet)
        self.audio_processor = None
        self.processing_thread = None
        
        # Connect reset button
        self.ResetButton.clicked.connect(self.reset_data)
        
        # Setup initial plot
        self.update_plot()
        
        # Start audio processing
        self.start_processing()
        
    @staticmethod
    def find_file(filename):
        """Find a file in the current working directory"""
        cwd = os.getcwd()
        file_path = os.path.join(cwd, filename)
        if os.path.exists(file_path):
            return file_path
        return None
    
    def start_processing(self):
        """Start the audio processing in a QThread"""
        # Create audio processor
        self.audio_processor = AudioProcessor(
            model_path=self.model_path,
            threshold=self.threshold,
            device=self.device
        )
        
        # Disable matplotlib plot updates in audio processor
        self.audio_processor.update_plot = lambda: None
        
        # Create processing thread
        self.processing_thread = AudioProcessingThread(self.audio_processor)
        self.processing_thread.new_data.connect(self.handle_new_data)
        self.processing_thread.start()
        
        print("Audio processing started in QThread")
    
    @pyqtSlot(float, float, float)
    def handle_new_data(self, timestamp, output, inference_time):
        """
        Handle new data from audio processing thread
        This runs on the main thread so matplotlib is safe
        """
        # Store data
        self.timestamps.append(timestamp)
        self.outputs.append(output)
        
        # Check if it's a detection
        if output > self.threshold:
            self.sneeze_count += 1
            self.detections.append({
                'timestamp': timestamp,
                'output': output
            })
            
            # Update sneeze counter
            self.update_sneeze_counter()
            
            print(f"[DETECTION] Sneeze #{self.sneeze_count} detected!")
        
        # Update plot
        self.update_plot()
    
    def update_sneeze_counter(self):
        """Update the sneeze counter spinbox"""
        self.SneezeCounterBox.setValue(self.sneeze_count)
    
    def update_plot(self):
        """Update the matplotlib plot"""
        self.ax.clear()
        
        if len(self.timestamps) > 0:
            # Plot model output over time
            self.ax.plot(self.timestamps, self.outputs, 'b-', linewidth=2, label='Model Output')
            
            # Plot threshold line
            self.ax.axhline(y=self.threshold, color='r', linestyle='--', 
                           linewidth=2, label=f'Threshold ({self.threshold})')
            
            # Highlight detections
            if self.detections:
                detection_times = [d['timestamp'] for d in self.detections]
                detection_values = [d['output'] for d in self.detections]
                
                self.ax.scatter(detection_times, detection_values, color='red', 
                              s=100, zorder=5, label=f'Sneezes ({self.sneeze_count})')
        
        # Set labels and styling
        self.ax.set_xlabel('Time (seconds)', fontsize=12)
        self.ax.set_ylabel('Model Output', fontsize=12)
        self.ax.set_title('Real-time Sneeze Detection', fontsize=14, fontweight='bold')
        self.ax.legend(loc='upper right')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_ylim(-0.1, 1.1)
        
        # Auto-scale x-axis
        if len(self.timestamps) > 0:
            self.ax.set_xlim(0, max(self.timestamps[-1] + 5, 30))
        
        self.figure.tight_layout()
        self.canvas.draw()
        self.SneezeGraphicsView.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)

    def reset_data(self):
        """Reset sneeze counter and plot data"""
        print("Resetting data...")
        
        # Reset counter
        self.sneeze_count = 0
        self.SneezeCounterBox.setValue(0)
        
        # Clear data
        self.timestamps.clear()
        self.outputs.clear()
        self.detections.clear()
        
        # Also clear audio processor data if it exists
        if self.audio_processor:
            self.audio_processor.timestamps.clear()
            self.audio_processor.outputs.clear()
            self.audio_processor.detections.clear()
        
        # Update plot
        self.update_plot()
        
        print("Data reset complete")
    
    def closeEvent(self, event):
        """Handle window close event"""
        print("Closing application...")
        
        # Stop audio processing thread
        if self.processing_thread:
            self.processing_thread.stop()
            # Wait for thread to finish with timeout
            if not self.processing_thread.wait(3000):  # 3 second timeout
                print("Warning: Thread did not stop gracefully")
                self.processing_thread.terminate()
                self.processing_thread.wait()
        
        # Terminate PyAudio
        if self.audio_processor and self.audio_processor.audio:
            self.audio_processor.audio.terminate()
        
        print("Application closed successfully")
        event.accept()
    
    def resizeEvent(self, event):
        """Handle window resize"""
        super().resizeEvent(event)
        self.SneezeGraphicsView.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)


def main():
    """Main entry point for the application"""
    app = QApplication(sys.argv)
    
    # Find model file in current directory
    model_files = [f for f in os.listdir(os.getcwd()) if f.endswith('.pth')]
    if not model_files:
        print("Error: No .pth model file found in current directory")
        sys.exit(1)
    
    model_path = os.path.join(os.getcwd(), model_files[0])
    print(f"Using model: {model_path}")
    
    # Configuration
    threshold = 0.7  # Adjust as needed
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create and show main window
    window = MainWindow(
        model_path=model_path,
        threshold=threshold,
        device=device
    )
    window.setWindowTitle("Sneeze Detection System")
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()