from datetime import datetime
from fastapi import APIRouter
from utils.formatting import format_response
from utils.logger_config import get_logger

logging = get_logger()
router_mmi = APIRouter()

@router_mmi.post("/trigger_mmi", tags=["mmi"])
async def trigger_mmi(input_data: dict):
    logging.info("MMI trigger endpoint hit.")
    
    response = format_response(
        message="MMI processing completed.",
        data=input_data
    )
    return response