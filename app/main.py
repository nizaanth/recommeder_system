from __future__ import annotations

import logging
from typing import Dict, List, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .model import movie_recommender_service
from .schemas import (
    RecommendRequest,
    RecommendResponse,
    RandomMoviesRequest,
    RandomMoviesResponse,
    TrainResponse,
    ModelInfoResponse,
    ErrorResponse
)


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

app = FastAPI(title="Movie Recommendation API", version="1.0.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def load_model() -> None:
    """Load or train the model on startup"""
    try:
        movie_recommender_service.load_or_train()
        LOGGER.info("Model loaded successfully on startup")
    except Exception as e:
        LOGGER.error("Failed to load model on startup: %s", str(e))
        # Don't raise to allow the app to start
        pass


@app.get("/health")
def health() -> Dict[str, Any]:
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "service": "movie-recommender",
        "model_loaded": movie_recommender_service.is_loaded,
        "movie_count": len(movie_recommender_service.movie_titles) if movie_recommender_service.is_loaded else 0
    }


# POST endpoint for programmatic access
@app.post("/recommend", response_model=RecommendResponse)
def recommend_movies_post(request: RecommendRequest) -> RecommendResponse:
    """
    Get movie recommendations based on a given movie title (POST).
    """
    if not movie_recommender_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        recommendations = movie_recommender_service.recommend_movies(
            request.movie_title, 
            request.top_n
        )
        return RecommendResponse(
            original_movie=request.movie_title,
            recommendations=recommendations
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        LOGGER.error("Error getting recommendations: %s", str(e))
        raise HTTPException(status_code=500, detail="Internal server error")


# GET endpoint for browser testing
@app.get("/recommend", response_model=RecommendResponse)
def recommend_movies_get(
    movie_title: str = Query(..., description="Title of the movie to get recommendations for"),
    top_n: int = Query(5, ge=1, le=20, description="Number of recommendations to return (1-20)")
) -> RecommendResponse:
    """
    Get movie recommendations based on a given movie title (GET).
    """
    if not movie_recommender_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        recommendations = movie_recommender_service.recommend_movies(movie_title, top_n)
        return RecommendResponse(
            original_movie=movie_title,
            recommendations=recommendations
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        LOGGER.error("Error getting recommendations: %s", str(e))
        raise HTTPException(status_code=500, detail="Internal server error")


# POST endpoint for programmatic access
@app.post("/random-movies", response_model=RandomMoviesResponse)
def get_random_movies_post(request: RandomMoviesRequest) -> RandomMoviesResponse:
    """
    Get random movies from the dataset (POST).
    """
    if not movie_recommender_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        movies = movie_recommender_service.get_random_movies(request.count)
        return RandomMoviesResponse(movies=movies)
    except Exception as e:
        LOGGER.error("Error getting random movies: %s", str(e))
        raise HTTPException(status_code=500, detail="Internal server error")


# GET endpoint for browser testing
@app.get("/random-movies", response_model=RandomMoviesResponse)
def get_random_movies_get(
    count: int = Query(10, ge=1, le=50, description="Number of random movies to return (1-50)")
) -> RandomMoviesResponse:
    """
    Get random movies from the dataset (GET).
    """
    if not movie_recommender_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        movies = movie_recommender_service.get_random_movies(count)
        return RandomMoviesResponse(movies=movies)
    except Exception as e:
        LOGGER.error("Error getting random movies: %s", str(e))
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/retrain", response_model=TrainResponse)
def retrain() -> TrainResponse:
    """Retrain the recommendation model from scratch"""
    try:
        movie_recommender_service.retrain()
        if movie_recommender_service.is_loaded and hasattr(movie_recommender_service, '_model'):
            return TrainResponse(
                message="Model retrained successfully",
                movie_count=len(movie_recommender_service._model.movies_df),
                vocabulary_size=len(movie_recommender_service._model.feature_names)
            )
        else:
            return TrainResponse(
                message="Model retraining initiated",
                movie_count=0,
                vocabulary_size=0
            )
    except Exception as e:
        LOGGER.error("Error retraining model: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Error retraining model: {str(e)}")


@app.get("/model-info", response_model=ModelInfoResponse)
def get_model_info() -> ModelInfoResponse:
    """Get information about the currently loaded model"""
    if not movie_recommender_service.is_loaded:
        return ModelInfoResponse(
            is_loaded=False,
            movie_count=None,
            vocabulary_size=None,
            available_movies_count=None
        )
    
    return ModelInfoResponse(
        is_loaded=True,
        movie_count=len(movie_recommender_service._model.movies_df),
        vocabulary_size=len(movie_recommender_service._model.feature_names),
        available_movies_count=len(movie_recommender_service.movie_titles)
    )


@app.get("/movies", response_model=List[str])
def get_available_movies() -> List[str]:
    """Get list of all available movie titles in the dataset"""
    if not movie_recommender_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return movie_recommender_service.movie_titles


@app.get("/")
def root() -> Dict[str, Any]:
    """Root endpoint with API information"""
    return {
        "message": "Movie Recommendation API",
        "version": "1.0.0",
        "model_loaded": movie_recommender_service.is_loaded,
        "available_movies": len(movie_recommender_service.movie_titles) if movie_recommender_service.is_loaded else 0,
        "endpoints": {
            "GET /health": "Health check",
            "GET /recommend?movie_title=Title&top_n=5": "Get movie recommendations",
            "POST /recommend": "Get movie recommendations (JSON body)",
            "GET /random-movies?count=10": "Get random movies",
            "POST /random-movies": "Get random movies (JSON body)",
            "POST /retrain": "Retrain the model",
            "GET /model-info": "Get model information",
            "GET /movies": "List all available movies"
        }
    }


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            details=str(exc) if exc.status_code >= 500 else None
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler"""
    LOGGER.error("Unhandled exception: %s", str(exc))
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            details=str(exc)
        ).dict()
    )


