from dotenv import load_dotenv
load_dotenv()
from langsmith import Client

print(list(Client().list_projects(limit=1)))