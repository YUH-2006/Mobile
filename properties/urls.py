from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('house/<int:pk>/', views.property_detail, name='property_detail'),
    path('register/', views.register, name='register'),
    path('predict/', views.predict_price, name='predict'),
    # THÊM DÒNG NÀY ĐỂ MỞ CỔNG CHO TAB CHAT
    path('chat/', views.chat_tu_van, name='chat_tu_van'),
    # Tạo, sửa, xóa nhà
    path('house/new/', views.property_create, name='property_create'),
    path('house/<int:pk>/edit/', views.property_edit, name='property_edit'),
    path('house/<int:pk>/delete/', views.property_delete, name='property_delete'),
]