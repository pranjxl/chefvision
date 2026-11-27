from django.conf import settings

from . import jobs


def site(request):
    """Values every page needs: the AI kitchen's status for the header, and the project link."""
    return {
        "ai_online": jobs.worker_online(),
        "show_ai_status": settings.JOB_MODE == "remote",
        "github_url": settings.GITHUB_URL,
    }
