from django.urls import path
from .views import home, detect_plate
from . import views

urlpatterns = [
    path('', home, name="home"),
    path('detect/', detect_plate, name="detect_plate"),
    # Reports
    path("reports/", views.reports_page, name="reports_page"),
    path("reports/data/", views.reports_data, name="reports_data"),
]
