import librosa
import numpy as np
import matplotlib.pyplot as plt
import os

def run_fxlms(filepath, mu=0.0059, filter_length=128):
    """
    Simulates a standard Fixed-Step FxLMS ANC system.
    """
    print(f"Loading {os.path.basename(filepath)}...")
    
    x, sr = librosa.load(filepath, sr=16000, duration=2.0)
    N = len(x)
    
    # Primary Path (P) & Secondary Path (S)
    P = np.zeros(64); P[12] = 1.0; P[13] = 0.5; P[14] = 0.2  
    S = np.zeros(32); S[5] = 1.0; S[6] = 0.3                
    S_hat = S.copy()
    
    # Pre-calculate Primary Noise at ear d(n) = P * x
    d_all = np.convolve(x, P, mode='full')[:N]
    
    # Filter and history buffers
    W = np.zeros(filter_length)            
    x_history = np.zeros(filter_length)    
    x_prime_history = np.zeros(filter_length) 
    x_filtered_history = np.zeros(len(S_hat)) 
    y_history = np.zeros(len(S))           
    
    e = np.zeros(N)                        
    
    print(f"Running FxLMS Loop with Step Size (mu) = {mu}...")
    
    for n in range(N):
        # Update raw noise history
        x_history[1:] = x_history[:-1]
        x_history[0] = x[n]
        
        # Primary Noise at ear for sample n
        d = d_all[n]
        
        # Calculate Anti-Noise (y)
        y_out = np.dot(W, x_history)
        
        # Update anti-noise history buffer
        y_history[1:] = y_history[:-1]
        y_history[0] = y_out
        
        # Calculate Anti-Noise at ear (y_prime)
        y_prime = np.dot(S, y_history)
        
        # Calculate Error at ear
        e[n] = d - y_prime
        
        # Generate Filtered-x sample
        x_filtered_history[1:] = x_filtered_history[:-1]
        x_filtered_history[0] = x[n]
        x_prime_current = np.dot(S_hat, x_filtered_history)
        
        # Shift and update Filtered-x history
        x_prime_history[1:] = x_prime_history[:-1]
        x_prime_history[0] = x_prime_current
        
        # Update control filter W
        W = W + mu * e[n] * x_prime_history
        
    # Calculate performance metric (Attenuation in dB)
    p_d = np.mean(d_all**2)
    p_e = np.mean(e**2)
    attenuation_db = 10 * np.log10(p_d / p_e) if p_e > 0 else 0
    
    print(f"Simulation complete! Overall Noise Attenuation: {attenuation_db:.2f} dB")
    
    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(d_all, label='Primary Noise at Ear (d)', alpha=0.6)
    plt.plot(e, label='Residual Noise at Ear (e)', alpha=0.75)
    plt.title(f'FxLMS Noise Cancellation (mu={mu}) | Attenuation: {attenuation_db:.2f} dB')
    plt.xlabel('Samples')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    test_file = os.path.join("data", "UrbanSound8K", "audio", "fold1", "101415-3-0-2.wav")
    run_fxlms(test_file, mu=0.0059, filter_length=128)