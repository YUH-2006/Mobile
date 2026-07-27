
from django import forms
from .models import Property

class PropertyForm(forms.ModelForm):
    class Meta:
        model = Property
        fields = ['tieu_de', 'loai_nha', 'dia_chi', 'gia', 'dien_tich', 'mo_ta', 'hinh_anh']
        labels = {
            'tieu_de': 'Tiêu đề',
            'loai_nha': 'Loại nhà',
            'dia_chi': 'Địa chỉ',
            'gia': 'Giá (VND)',
            'dien_tich': 'Diện tích (m²)',
            'mo_ta': 'Mô tả chi tiết',
            'hinh_anh': 'Hình ảnh',
        }
        widgets = {
            'tieu_de': forms.TextInput(attrs={'class': 'form-control'}),
            'loai_nha': forms.Select(attrs={'class': 'form-select'}),
            'dia_chi': forms.TextInput(attrs={'class': 'form-control'}),
            'gia': forms.NumberInput(attrs={'class': 'form-control'}),
            'dien_tich': forms.NumberInput(attrs={'class': 'form-control'}),
            'mo_ta': forms.Textarea(attrs={'class': 'form-control', 'rows': 5}),
            'hinh_anh': forms.ClearableFileInput(attrs={'class': 'form-control'}),
        }
