import pandas as pd
from sqlalchemy import create_engine

# CSV and DB details
csv_file = 'shashi_chowk/shashi_chowk_test_data.csv'
db_user = 'root'
db_pass = ''  # Fill in your MySQL password if set
db_host = 'localhost'
db_name = 'efkon_traffic_prediction'
table_name = 'shashi_chowk_test_data'

# Read CSV
df = pd.read_csv(csv_file)

# Create SQLAlchemy engine
engine = create_engine(f"mysql+mysqlconnector://{db_user}:{db_pass}@{db_host}/{db_name}")

# Write to MySQL (replace if you want to overwrite, append to add)
df.to_sql(table_name, con=engine, if_exists='replace', index=False)

print("CSV data imported successfully into MySQL table.")