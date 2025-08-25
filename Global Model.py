#!/usr/bin/env python
# coding: utf-8

# In[43]:


import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization, LSTM

# Define the global model
def create_global_model(input_shape, num_classes):
    model = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),

        Conv1D(filters=128, kernel_size=3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')  # Multi-class classification
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return model

# Set parameters (input_shape: 100 time steps, 54 features from sensors)
input_shape = (32, 54)  
num_classes = 12  # Assuming 12 activities in the dataset

# Create and save the initial global model
global_model = create_global_model(input_shape, num_classes)
global_model.save("initial_har_cnn_model.keras")  # Save for federated learning

print("Global model created and saved!")


# In[45]:


import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization, LSTM

# Define the global model
def create_global_model(input_shape, num_classes):
    model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(64, return_sequences=False),
    BatchNormalization(),
    Dropout(0.3),

    Dense(512, activation='relu'),
    Dropout(0.5),

    Dense(y_train.shape[1], activation='softmax')  # Multi-class classification
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return model

# Set parameters (input_shape: 100 time steps, 54 features from sensors)
input_shape = (32, 54)  
num_classes = 12  # Assuming 12 activities in the dataset

# Create and save the initial global model
global_model = create_global_model(input_shape, num_classes)
global_model.save("initial_har_lstm_model.keras")  # Save for federated learning

print("Global model created and saved!")


# In[33]:


import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical

# 📌 Path to dataset folder
data_folder = r"C:\NN\PAMAP2_Dataset\PAMAP2_Dataset\Protocol"

# 📌 Define column names
columns = ['timestamp', 'activityID', 'heart_rate'] + \
          [f'hand_{i}' for i in range(1, 18)] + \
          [f'chest_{i}' for i in range(1, 18)] + \
          [f'ankle_{i}' for i in range(1, 18)]

# 📌 Load all subject data
data_frames = []
for file_name in os.listdir(data_folder):
    if file_name.endswith('.dat'):
        file_path = os.path.join(data_folder, file_name)
        print(f"📥 Processing file: {file_name}")

        # Load dataset
        df = pd.read_csv(file_path, header=None, sep=' ', names=columns)

        # 🔹 Remove transient activities (activityID = 0)
        df = df[df['activityID'] != 0]

        # 🔹 Handle missing values
        df = df.fillna(0)

        # 🔹 Extract subject ID from filename
        subject_id = int(file_name.split('.')[0].replace("subject", "").strip())
        df['subjectID'] = subject_id

        data_frames.append(df)

# 📌 Combine all subject data
all_data = pd.concat(data_frames, ignore_index=True)
print(f"✅ Combined Data Shape: {all_data.shape}")

# 📌 Ignore subject 9
all_data = all_data[all_data['subjectID'] != 109]

# 📌 Extract unique subjects
subject_list = sorted(all_data['subjectID'].unique())
print(f"📌 Available Subjects: {subject_list}")

# 📌 Assign subjects for federated learning
client1_subjects = subject_list[:3]  # First 3 subjects
client2_subjects = subject_list[3:6]  # Next 3 subjects
test_subjects = subject_list[6:8]  # Last 2 subjects (Testing)

print(f"📌 Client 1 Subjects: {client1_subjects}")
print(f"📌 Client 2 Subjects: {client2_subjects}")
print(f"📌 Test Subjects: {test_subjects}")


# In[34]:


print(f"✅ Combined Data Shape: {all_data.shape}")


# In[35]:


# 📌 Define valid activity labels
original_labels = np.array([1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24])
label_mapping = {label: index for index, label in enumerate(original_labels)}

# 📌 Keep only valid activities
all_data = all_data[all_data['activityID'].isin(label_mapping.keys())]

# 📌 Extract features (X), labels (y), and subjects
X = all_data.drop(columns=['subjectID']).values
y = all_data['activityID'].map(label_mapping).values  # Convert to sequential indices
subject_ids = all_data['subjectID'].values

# 📌 Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 📌 Convert labels to one-hot encoding
num_classes = len(original_labels)
y_onehot = to_categorical(y, num_classes=num_classes)


# In[36]:


X.shape,y.shape


# In[ ]:





# In[37]:


# 📌 Separate data for each group BEFORE applying sliding window
X_client1, y_client1 = X[np.isin(subject_ids, client1_subjects)], y_onehot[np.isin(subject_ids, client1_subjects)]
X_client2, y_client2 = X[np.isin(subject_ids, client2_subjects)], y_onehot[np.isin(subject_ids, client2_subjects)]
X_test, y_test = X[np.isin(subject_ids, test_subjects)], y_onehot[np.isin(subject_ids, test_subjects)]

print(f"✅ Pre-split Data:")
print(f"🔹 Client 1 Raw: {X_client1.shape}")
print(f"🔹 Client 2 Raw: {X_client2.shape}")
print(f"🔹 Test Set Raw: {X_test.shape}")


# In[ ]:





# In[39]:


def sliding_window(X, y, window_size=100, step_size=100):  # NO OVERLAP
    X_windows, y_windows = [], []
    for i in range(0, len(X) - window_size, step_size):
        X_windows.append(X[i:i + window_size])
        y_windows.append(y[i + window_size // 2])  # Take middle label
    return np.array(X_windows), np.array(y_windows)

# 📌 Apply sliding window separately for each dataset
X_client1_win, y_client1_win = sliding_window(X_client1, y_client1, window_size=32, step_size=16)
X_client2_win, y_client2_win = sliding_window(X_client2, y_client2, window_size=32, step_size=16)
X_test_win, y_test_win = sliding_window(X_test, y_test, window_size=32, step_size=16)

print(f"✅ Windowed Data:")
print(f"🔹 Client 1: {X_client1_win.shape}")
print(f"🔹 Client 2: {X_client2_win.shape}")
print(f"🔹 Test Set: {X_test_win.shape}")


# In[ ]:





# In[40]:


# 📌 Save final datasets
np.save("X_client1.npy", X_client1_win)
np.save("y_client1.npy", y_client1_win)
np.save("X_client2.npy", X_client2_win)
np.save("y_client2.npy", y_client2_win)
np.save("X_test.npy", X_test_win)
np.save("y_test.npy", y_test_win)

print("✅ Data Saved Successfully!")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[2]:


import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical

# Path to dataset folder
data_folder = r"C:\NN\PAMAP2_Dataset\PAMAP2_Dataset\Protocol"

# Column names based on dataset documentation
columns = ['timestamp', 'activityID', 'heart_rate'] + \
          [f'hand_{i}' for i in range(1, 18)] + \
          [f'chest_{i}' for i in range(1, 18)] + \
          [f'ankle_{i}' for i in range(1, 18)]

# Load all .dat files
data_frames = []
for file in os.listdir(data_folder):
    if file.endswith('.dat'):
        file_path = os.path.join(data_folder, file)
        df = pd.read_csv(file_path, header=None, sep=' ', names=columns)
        df = df.fillna(0)  # Fill missing values with 0
        data_frames.append(df)

# Combine all data into one DataFrame
all_data = pd.concat(data_frames, ignore_index=True)

# Define valid activity labels
original_labels = np.array([1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24])
label_mapping = {label: index for index, label in enumerate(original_labels)}

# 🔹 Filter out rows where `activityID` is not in `original_labels`
all_data = all_data[all_data['activityID'].isin(label_mapping.keys())]

# 🔹 Extract features (X) and labels (y)
X = all_data  # Exclude non-sensor data
y = all_data['activityID'].map(label_mapping).values  # Map labels to sequential indices

# 🔹 Normalize the features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 🔹 Convert labels to categorical (One-hot encoding)
num_classes = len(original_labels)
y_onehot = to_categorical(y, num_classes=num_classes)

# 🔹 Save preprocessed dataset
np.save("X.npy", X)
np.save("y.npy", y_onehot)

print(f"Dataset saved successfully! Shapes -> X: {X.shape}, y: {y_onehot.shape}")


# In[3]:


from sklearn.preprocessing import StandardScaler

# Normalize the features
scaler = StandardScaler()
X_normalized = scaler.fit_transform(X)

print("Normalized Features Shape:", X_normalized.shape)


# In[4]:


import numpy as np

def sliding_window(X, y, window_size=100, step_size=50):
    X_windows = []
    y_windows = []
    for i in range(0, len(X) - window_size, step_size):
        X_windows.append(X[i:i + window_size])  # Features for the window
        y_windows.append(y[i + window_size // 2])  # Label from the middle of the window
    
    # Convert to numpy arrays and change data type
    X_windows = np.array(X_windows, dtype=np.float32)
    y_windows = np.array(y_windows, dtype=np.float32)
    
    return X_windows, y_windows

# Apply sliding window segmentation
window_size = 32  # Number of time steps per window
step_size = 16    # Overlap between windows
X_windows, y_windows = sliding_window(X_normalized, y_onehot, window_size, step_size)

print("Segmented Features Shape:", X_windows.shape)  # (samples, time_steps, features)
print("Segmented Labels Shape:", y_windows.shape)    # (samples,)


# In[ ]:





# In[ ]:


# Define subject IDs for each client and the test set
client1_subject_ids = [1, 2, 3]
client2_subject_ids = [4, 5, 6]
test_subject_ids = [7, 8]

# Filter data for each client and the test set
client1_data = all_data_normalized[all_data_normalized['subject_id'].isin(client1_subject_ids)]
client2_data = all_data_normalized[all_data_normalized['subject_id'].isin(client2_subject_ids)]
test_data = all_data_normalized[all_data_normalized['subject_id'].isin(test_subject_ids)]

# Drop subject_id column for training and testing
X_client1 = client1_data.drop(columns=['subject_id', 'activityID'])
y_client1 = client1_data['activityID']
X_client2 = client2_data.drop(columns=['subject_id', 'activityID'])
y_client2 = client2_data['activityID']
X_test = test_data.drop(columns=['subject_id', 'activityID'])
y_test = test_data['activityID']

# Convert labels to one-hot encoding
y_client1 = to_categorical(y_client1, num_classes=num_classes)
y_client2 = to_categorical(y_client2, num_classes=num_classes)
y_test = to_categorical(y_test, num_classes=num_classes)

# Save the datasets
np.save("X_client1.npy", X_client1)
np.save("y_client1.npy", y_client1)
np.save("X_client2.npy", X_client2)
np.save("y_client2.npy", y_client2)
np.save("X_test.npy", X_test)
np.save("y_test.npy", y_test)

print(f"✅ Data split successfully!\nClient 1: {X_client1.shape}, Client 2: {X_client2.shape}, Test: {X_test.shape}")


# In[ ]:





# In[ ]:





# In[5]:


from sklearn.model_selection import train_test_split

# Load the original dataset
X = np.load("X.npy")  # Shape: (num_samples, num_features)
y = np.load("y.npy")  # Shape: (num_samples, num_classes)

# Split into training and testing sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X_windows, y_windows, test_size=0.20, random_state=42, )

# Save the test dataset
np.save("X_test_raw.npy", X_test)
np.save("y_test_raw.npy", y_test)


# In[12]:


X_train.shape


# In[ ]:





# In[ ]:





# In[ ]:





# In[9]:


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
X = np.load("X_train_windows.npy")  # Expected shape: (38856, 100, 51)
y = np.load("y_train_windows.npy")  # Expected shape: (38856, 12)

# ✅ Fix feature dimension if needed (Ensure 54 features)

# ✅ Split data while keeping the time-step structure
X_client1, X_client2, y_client1, y_client2 = train_test_split(
    X_train, y_train, test_size=0.30, random_state=42, stratify=y.argmax(axis=1)  # 70-30 split
)

# Save datasets
np.save("X_client1.npy", X_client1)  # Shape: (N1, 100, 54)
np.save("y_client1.npy", y_client1)
np.save("X_client2.npy", X_client2)  # Shape: (N2, 100, 54)
np.save("y_client2.npy", y_client2)

print(f"✅ Data split successfully!\nClient 1: {y_client1.shape}, Client 2: {y_client2.shape}")


# In[ ]:


print(f"Client 1 Data Shape: {np.load('X_client1.npy').shape}")
print(f"Client 2 Data Shape: {np.load('X_client2.npy').shape}")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




