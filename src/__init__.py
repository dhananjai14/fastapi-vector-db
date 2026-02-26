# Application factory
from fastapi import FastAPI
from blueprints.health_check_route import router
from blueprints.mmi_route import router_mmi
from blueprints.rag_route import router_rag


def create_app():
    app = FastAPI(title="ControlCoverageApp")
    
    # Register Routers
    app.include_router(router)
    app.include_router(router_mmi)
    app.include_router(router_rag)

    
    return app