from src.data_preprocessing import load_data
from src.model import get_model
from src.train import train_model

def main():
    data = load_data('data/train.csv')
    
    model = get_model()
    train_model(data, model)

if __name__ == "__main__":
    main()