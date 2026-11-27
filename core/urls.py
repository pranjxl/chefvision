from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("recipes/", views.recipe_list, name="recipe_list"),
    path("recipes/<int:pk>/", views.recipe_detail, name="recipe_detail"),
    path("recipes/<int:pk>/image/", views.recipe_image, name="recipe_image"),
    path("recipes/<int:pk>/image/retry/", views.recipe_image_retry, name="recipe_image_retry"),
    path("cook/", views.cook, name="cook"),
    path("cook/detect/", views.cook_detect, name="cook_detect"),
    path("jobs/<uuid:pk>/", views.job_status, name="job_status"),
    path("gallery/", views.gallery, name="gallery"),
    path("about/", views.about, name="about"),
    path("recipes/<int:pk>/picture.jpg", views.recipe_image_file, name="recipe_image_file"),
    path("cook/generate/", views.cook_generate, name="cook_generate"),
    path("api/match/", views.api_match, name="api_match"),
    path("health/", views.health, name="health"),
]
