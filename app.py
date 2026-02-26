import os
from dotenv import load_dotenv
import uvicorn
from src import create_app
from utils.logger_config import get_logger


logging = get_logger()
load_dotenv()

app = create_app()

if __name__ == '__main__':
    uvicorn.run(app)