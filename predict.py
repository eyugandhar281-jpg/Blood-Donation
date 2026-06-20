import os
import sys
import joblib
import pandas as pd

def predict_donation(recency, frequency, monetary, time):
    """
    Predicts if a donor is likely to donate blood in the future.
    
    Parameters:
    recency (int/float): Months since last donation
    frequency (int): Total number of donations
    monetary (int/float): Total blood donated in c.c.
    time (int/float): Months since first donation
    
    Returns:
    str: "Likely to Donate" or "Not Likely to Donate"
    """
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blood_donation_model.pkl")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model file '{model_path}' not found. "
            "Please run 'train.py' first to train the model and save it."
        )
    
    # Load the trained model pipeline (which contains the scaling step and best classifier)
    pipeline = joblib.load(model_path)
    
    # Create input DataFrame with correct column names matching the training stage
    input_data = pd.DataFrame([[recency, frequency, monetary, time]], 
                               columns=['Recency', 'Frequency', 'Monetary', 'Time'])
    
    # Perform prediction
    prediction = pipeline.predict(input_data)[0]
    
    if prediction == 1:
        return "Likely to Donate"
    else:
        return "Not Likely to Donate"

if __name__ == "__main__":
    print("="*50)
    print("BLOOD DONATION FORECAST - PREDICTION UTILITY")
    print("="*50)
    
    # If command line arguments are provided, parse and run prediction
    if len(sys.argv) == 5:
        try:
            r = float(sys.argv[1])
            f = int(sys.argv[2])
            m = float(sys.argv[3])
            t = float(sys.argv[4])
            
            result = predict_donation(r, f, m, t)
            print(f"\nInputs: Recency={r}, Frequency={f}, Monetary={m}, Time={t}")
            print(f"Prediction: {result}")
        except ValueError:
            print("Error: Please check that all arguments are numerical values.")
            print("Usage: python predict.py <recency> <frequency> <monetary> <time>")
    else:
        print("\nRunning Sample Predictions...")
        # Test cases:
        # 1. High frequency, low recency (likely to donate)
        # 2. High recency, low frequency (not likely to donate)
        samples = [
            {"recency": 2, "frequency": 12, "monetary": 3000, "time": 24}, # Active regular donor
            {"recency": 24, "frequency": 1, "monetary": 250, "time": 24},   # One-time donor long ago
            {"recency": 4, "frequency": 5, "monetary": 1250, "time": 12},   # Relatively new frequent donor
        ]
        
        try:
            for idx, sample in enumerate(samples, 1):
                res = predict_donation(
                    sample["recency"], 
                    sample["frequency"], 
                    sample["monetary"], 
                    sample["time"]
                )
                print(f"\nSample {idx}:")
                print(f"  Recency (months since last donation): {sample['recency']}")
                print(f"  Frequency (number of donations):      {sample['frequency']}")
                print(f"  Monetary (total blood donated c.c.): {sample['monetary']}")
                print(f"  Time (months since first donation):  {sample['time']}")
                print(f"  Prediction:                          {res}")
        except FileNotFoundError as e:
            print(f"\n{e}")
            print("\nDemo Data prediction test:")
            print("Note: Run 'train.py' or 'main.py' to generate 'blood_donation_model.pkl' first.")
            print("Sample input list for prediction: [Recency, Frequency, Monetary, Time]")
