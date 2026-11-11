import os
import librosa

# Define the path to fold1
fold1_path = os.path.join("data", "UrbanSound8K", "audio", "fold1")

print("--- Starting Audio Test ---")

if os.path.exists(fold1_path):
    # Find the first .wav file in the folder
    audio_files = [f for f in os.listdir(fold1_path) if f.endswith('.wav')]
    
    if audio_files:
        sample_file = os.path.join(fold1_path, audio_files[0])
        print(f"Found audio file: {sample_file}")
        
        # Load the audio (resampling to 16kHz is standard for ANC simulation)
        print("Loading audio through Librosa...")
        y, sr = librosa.load(sample_file, sr=16000)
        
        print("\n--- Audio Stats ---")
        print(f"Sample Rate: {sr} Hz")
        print(f"Duration: {len(y)/sr:.2f} seconds")
        print(f"Array Shape: {y.shape}")
        print("\nSuccess! Your environment can read and process the dataset.")
    else:
        print("Error: No .wav files found in fold1. Check how you extracted the files.")
else:
    print(f"Error: Could not find path {fold1_path}. Double-check your folder names.")