import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

class DeepChemNet(nn.Module):
    def __init__(self, input_dim):
        super(DeepChemNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.network(x)

def train_pytorch_model(base_dir):
    print("--- Phase 1: Deep Chemical Learning initialization ---")
    in_file = os.path.join(base_dir, "data", "nlrp3_featurized_clean.csv")
    df = pd.read_csv(in_file)
    
    target = "pIC50"
    cols_to_drop = [target, "Smiles", "Compound Name", "ChEMBL_ID"]
    X = df.drop(columns=[c for c in cols_to_drop if c in df.columns]).astype(np.float32)
    y = df[target].values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    std_features = [c for c in X.columns if not (c.startswith('FP_') or c == 'Action_Encoded')]
    
    X_train[std_features] = scaler.fit_transform(X_train[std_features])
    X_test[std_features] = scaler.transform(X_test[std_features])
    
    train_dataset = TensorDataset(torch.tensor(X_train.values), torch.tensor(y_train).view(-1, 1))
    test_dataset = TensorDataset(torch.tensor(X_test.values), torch.tensor(y_test).view(-1, 1))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    input_dim = X.shape[1]
    model = DeepChemNet(input_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    print(f"Training PyTorch Model with {input_dim} mathematical features...")
    
    epochs = 50
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        if (epoch+1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Training Loss: {epoch_loss/len(train_loader):.4f}")
            
    model.eval()
    with torch.no_grad():
        test_preds = model(torch.tensor(X_test.values)).numpy().flatten()
        
    r2 = r2_score(y_test, test_preds)
    rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    
    print("\\n--- PyTorch Neural Network Validation ---")
    print(f"Deep ChemNet Test R^2:   {r2:.3f}")
    print(f"Deep ChemNet Test RMSE:  {rmse:.3f}")
    
    os.makedirs(os.path.join(base_dir, "models"), exist_ok=True)
    model_out = os.path.join(base_dir, "models", "deep_chem_model.pth")
    torch.save(model.state_dict(), model_out)
    print(f"Advanced Neural Network saved to {model_out}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_pytorch_model(base_dir)
