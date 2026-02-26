from datetime import datetime
from fastapi import APIRouter
from utils.formatting import format_response
from utils.logger_config import get_logger

logging = get_logger()
router = APIRouter()

@router.get("/")
def index():
    logging.info("Health check endpoint hit.")
    # Use the Service layer for logic
    current_time = datetime.now()
    
    # Use the Utils layer for formatting
    response = format_response(
        message="Welcome. Health check successful.",
        data={"server_time": current_time}
    )
    return response

