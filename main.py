import os
import sys

# Import project modules
from train import load_and_preprocess_data, train_and_evaluate
from predict import predict_donation

def print_menu():
    print("\n" + "="*50)
    print("      BLOOD DONATION FORECAST SYSTEM")
    print("="*50)
    print("1. Train/Retrain Models & Save Best Classifier")
    print("2. Run Demo Sample Predictions")
    print("3. Predict for a Custom Donor (Interactive)")
    print("4. Exit")
    print("="*50)

def handle_custom_prediction():
    print("\n--- Custom Donor Input ---")
    try:
        recency = float(input("Enter Recency (months since last donation): "))
        frequency = int(input("Enter Frequency (number of donations): "))
        monetary = float(input("Enter Monetary (total blood donated in c.c.): "))
        time = float(input("Enter Time (months since first donation): "))
        
        # Validations
        if recency < 0 or frequency < 0 or monetary < 0 or time < 0:
            print("Error: Input values must be non-negative.")
            return
            
        if time < recency:
            print("Warning: Time since first donation should generally be greater than or equal to recency (time since last donation).")
            
        result = predict_donation(recency, frequency, monetary, time)
        print("\n" + "-"*35)
        print(f"Prediction Result: {result.upper()}")
        print("-"*35)
        
    except ValueError:
        print("\nError: Please enter valid numerical values.")
    except FileNotFoundError as e:
        print(f"\n{e}")
        print("Please train the model first by selecting Option 1.")

def run_samples():
    print("\n--- Running Sample Predictions ---")
    samples = [
        {"recency": 2, "frequency": 10, "monetary": 2500, "time": 22, "desc": "Regular donor, recently donated"},
        {"recency": 24, "frequency": 1, "monetary": 250, "time": 24, "desc": "One-time donor, long ago"},
        {"recency": 4, "frequency": 5, "monetary": 1250, "time": 12, "desc": "Recent frequent donor"},
        {"recency": 12, "frequency": 2, "monetary": 500, "time": 16, "desc": "Occasional donor, overdue"}
    ]
    
    try:
        for idx, s in enumerate(samples, 1):
            res = predict_donation(s["recency"], s["frequency"], s["monetary"], s["time"])
            print(f"\nDonor Profile {idx} ({s['desc']}):")
            print(f"  Recency: {s['recency']} mo | Frequency: {s['frequency']} times | Monetary: {s['monetary']} cc | Time: {s['time']} mo")
            print(f"  System Prediction: {res}")
    except FileNotFoundError as e:
        print(f"\n{e}")
        print("Please train the model first by selecting Option 1.")

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else '.'
    data_file_path = os.path.join(script_dir, "data", "blood_donation.csv")
    model_file_path = os.path.join(script_dir, "blood_donation_model.pkl")
    
    # Auto-train if model doesn't exist
    if not os.path.exists(model_file_path):
        print("No trained model found. Initiating auto-training process...")
        try:
            X, y, df = load_and_preprocess_data(data_file_path)
            train_and_evaluate(X, y, df)
        except Exception as e:
            print(f"Auto-training failed: {e}")
            print("You can try training manually using Option 1 in the menu.")
            
    while True:
        print_menu()
        choice = input("Enter your choice (1-4): ").strip()
        
        if choice == '1':
            print("\nInitiating training process...")
            try:
                X, y, df = load_and_preprocess_data(data_file_path)
                train_and_evaluate(X, y, df)
            except Exception as e:
                print(f"Error during training: {e}")
        elif choice == '2':
            run_samples()
        elif choice == '3':
            handle_custom_prediction()
        elif choice == '4':
            print("\nThank you for using the Blood Donation Forecast System. Goodbye!")
            break
        else:
            print("\nInvalid choice. Please select a valid option from the menu.")

if __name__ == "__main__":
    main()
