import pandas as pd

def load_data(path):
    data = pd.read_csv(path)
    #data = data[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'SalePrice']]
    #data = data.dropna()
    return data