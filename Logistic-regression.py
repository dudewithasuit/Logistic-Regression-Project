
# 0) Imports
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder


# 1) Load / prepare data
# --------------------------------------------------
# Assumptions (edit as needed):
#   - Binary classification with labels in {0,1}
#   - X is an (m, n) feature matrix (no bias column yet)
#   - y is an (m,) label vector

# TODO: replace with your real data loading
def load_data():
    data = pd.read_csv("StudentPerformanceFactors.csv")

    # Handle missing values
    data['Teacher_Quality'] = data['Teacher_Quality'].fillna(data['Teacher_Quality'].mode()[0])
    data['Parental_Education_Level'] = data['Parental_Education_Level'].fillna(data['Parental_Education_Level'].mode()[0])
    data['Distance_from_Home'] = data['Distance_from_Home'].fillna(data['Distance_from_Home'].mode()[0])

    # Create binary target variable
    mean_exam = data['Exam_Score'].mean()
    data['Above_Average'] = (data['Exam_Score'] > mean_exam).astype(int)

    # Identify categorical columns
    categorical_columns = [col for col in data.columns if data[col].dtype == 'object']

    # One-hot encode categorical features
    dummy = pd.get_dummies(data[categorical_columns], drop_first=True)
    data = data.drop(columns=categorical_columns, inplace=False)
    data = pd.concat([data, dummy], axis=1)

    # Drop unnecessary columns
    X = data.drop(['Exam_Score', 'Above_Average'], axis=1)
    y = data['Above_Average']

    # Select a subset of features (adding more features as requested)
    selected_features = [
        'Hours_Studied', 
        'Previous_Scores',
        'Sleep_Hours',
        'Physical_Activity',
        'Tutoring_Sessions',
        'Attendance',
        'Parental_Involvement_Medium',
        'Motivation_Level_Medium'
    ]

    X = X[selected_features]

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    # Scale features
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert scaled arrays to DataFrames
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    return X_train_scaled, X_test_scaled, y_train, y_test

X_train, X_test, y_train, y_test = load_data()
m = X_train.shape[0]
n = X_train.shape[1]

# Add bias column to training data
X = np.column_stack([np.ones(m), X_train])  # shape: (m, n+1)
n_with_bias = X.shape[1]

# Add bias column to test data
X_test_biased = np.column_stack([np.ones(X_test.shape[0]), X_test])


# 2) Utility functions: sigmoid, loss, gradient, prediction
# --------------------------------------------------
def sigmoid(z):
    # σ(z) = 1 / (1 + e^-z)
    return 1 / (1 + np.exp(-z))

def predict_proba(X, w):
    # p = σ(Xw)
    return sigmoid(X @ w)

def binary_cross_entropy(y_true, y_prob, eps=1e-12):
    # Log-loss = - [ y log(p) + (1-y) log(1-p) ]
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))
    
def gradient(X, y_true, y_prob):
    # ∂J/∂w = (1/m) X^T (p - y)
    m = X.shape[0]
    return (1 / m) * X.T @ (y_prob - y_true)


# 3) Initialize parameters
# --------------------------------------------------
# TODO: set the initial values for the parameters
w = np.zeros(n_with_bias) # Initialize weights to zeros
print("Initial parameters (w):")
print(w) # Print initial parameters
    
# 4) Hyperparameters
# --------------------------------------------------
# TODO: set learning_rate and num_iterations
learning_rate = 1
num_iterations = 2000

# For tracking
cost_history = []


# 5) Gradient Descent loop
# --------------------------------------------------
for i in range(num_iterations):
    # Forward pass: compute probabilities
    y_prob = predict_proba(X, w)
    
    # Compute loss (log-loss / cross-entropy)
    cost = binary_cross_entropy(y_train, y_prob)
    cost_history.append(cost)
    
    # Backward pass: compute gradient
    grad = gradient(X, y_train, y_prob)
    
    # Parameter update
    w -= learning_rate * grad


    
# 6) Final parameters
# --------------------------------------------------
print("Final parameters (w):")
print(w)  # w[0] is bias term


# 7) Plot: Cost vs Iterations
# --------------------------------------------------
plt.figure()
plt.plot(range(len(cost_history)), cost_history)
plt.xlabel("Iteration")
plt.ylabel("Cost (Log-Loss)")
plt.title("Training: Cost vs. Iterations")
plt.grid(True)
plt.show()


# 8) Plot: Cost vs 3 of the most important parameters
# --------------------------------------------------
# Idea: pick 3 parameters (excluding bias) by magnitude after training,
# then sweep each parameter around its learned value while holding others fixed,
# and plot the (1D) cost curve for each.
#At the end of training, you have a weight vector w (parameters). You also have a 
# cost function 𝐽 ( 𝑤)
#J(w), which tells you how good or bad those weights are.

#Normally, we look at cost vs iterations (how the loss decreases over time). But sometimes it’s useful to see:
# “What happens to the cost if I wiggle just one parameter, while keeping all others fixed?”

# That’s what the sweep does.
#For each candidate value in the sweep, we create a temporary weight vector w_tmp.
# We replace the chosen parameter with val.
# Then we compute the cost 𝐽 (𝑤_tmp ) using the same dataset.
# Append that cost to a list.

#We plot:

#x-axis: the parameter’s value (from the sweep)

#y-axis: the cost computed at that parameter value

#This shows the “sensitivity curve” of the cost with respect to that parameter.

# Identify top-3 parameters by |w| (excluding bias at index 0)

param_indices = np.argsort(np.abs(w[1:]))[::-1][:3] + 1  # shift by 1 to skip bias
print("Plotting cost sensitivity for parameter indices:", param_indices)

def compute_cost_given_w(mod_w):
    # Helper to compute cost for a modified parameter vector
    y_hat_mod = predict_proba(X, mod_w)
    return binary_cross_entropy(y_train, y_hat_mod)

# For each chosen parameter, sweep values and compute cost
for idx in param_indices:
    center = w[idx]
    #  choose a sensible sweep range; here: ±1.0 around the trained value
    sweep = np.linspace(center - 1.0, center + 1.0, 60)

    costs = []
    for val in sweep:
        w_tmp = w.copy()
        w_tmp[idx] = val
        costs.append(compute_cost_given_w(w_tmp))

    plt.figure()
    plt.plot(sweep, costs)
    plt.xlabel(f"Parameter w[{idx}]")
    plt.ylabel("Cost (Log-Loss)")
    plt.title(f"Cost vs Parameter w[{idx}] (holding others fixed)")
    plt.grid(True)
    plt.show()


# 9) (Optional) Inference helper
# --------------------------------------------------
def predict_label(X_new, w, threshold=0.5):
    # Returns 0/1 predictions based on threshold
    return (predict_proba(X_new, w) >= threshold).astype(int)

# Calculate and print accuracy for training and test sets
train_preds = predict_label(X, w)
train_accuracy = (train_preds == y_train).mean()
print(f"Training accuracy: {train_accuracy:.4f}")

test_preds = predict_label(X_test_biased, w)
test_accuracy = (test_preds == y_test).mean()
print(f"Test accuracy: {test_accuracy:.4f}")
