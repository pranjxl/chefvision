from celery import shared_task


@shared_task
def ping() -> str:
    """Trivial task used to verify the Celery worker + Redis wiring."""
    return "pong"


@shared_task
def generate_dish_image(recipe_id: int) -> str:
    """Draw the dish for an AI-generated recipe on the GPU. Runs in the Celery worker."""
    from core.imaging import make_image
    return make_image(recipe_id)
