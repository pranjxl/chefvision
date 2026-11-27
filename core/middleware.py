"""Security headers that Django does not set by default."""

# htmx is configured (see base.html) not to inject <style> or use eval, so no 'unsafe-inline' scripts are needed.
CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' https://fonts.googleapis.com",
    "style-src-attr 'unsafe-inline'",              # a few style="width:60%" attributes (match bars)
    "font-src 'self' https://fonts.gstatic.com",
    "img-src 'self' data: blob:",                  # blob: for photo thumbnails taken in the browser
    "media-src 'self' blob:",                      # blob: for the camera preview and video frame grabbing
    "connect-src 'self'",
    "form-action 'self'",
    "base-uri 'self'",
    "frame-ancestors 'none'",
    "object-src 'none'",
])


class SecurityHeadersMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        response = self.get_response(request)
        if not request.path.startswith("/admin/"):   # the admin ships its own inline scripts
            response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response
