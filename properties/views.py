import sys
import io
if sys.version_info >= (3, 7):
    sys.stdout.reconfigure(encoding='utf-8')
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from django.shortcuts import render, get_object_or_404, redirect
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required 
from django.contrib.auth import authenticate, login
from .models import Property
from .forms import PropertyForm
import pandas as pd
import joblib
import os
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from groq import Groq

# 1. Hàm xem trang chủ (Bắt buộc đăng nhập)
@login_required
def home(request):
    tat_ca_nha = Property.objects.all().order_by('-ngay_dang')
    return render(request, 'properties/home.html', {'properties': tat_ca_nha})

# 2. Hàm xem chi tiết nhà
def property_detail(request, pk):
    house = get_object_or_404(Property, pk=pk)
    return render(request, 'properties/detail.html', {'house': house})

# 3. Hàm đăng ký thành viên
def register(request):
    if request.method == 'POST':
        u_name = request.POST.get('username')
        p_word = request.POST.get('password')
        re_p_word = request.POST.get('re_password')
        
        if User.objects.filter(username=u_name).exists():
            return render(request, 'properties/register.html', {'error': 'Tài khoản này đã tồn tại!'})
            
        if p_word != re_p_word:
            return render(request, 'properties/register.html', {'error': 'Mật khẩu xác nhận không trùng khớp!'})
            
        User.objects.create_user(username=u_name, password=p_word)
        return redirect('login')
        
    return render(request, 'properties/register.html')

# 4. Hàm đăng nhập phân luồng 
def custom_login(request):
    if request.method == 'POST':
        u_name = request.POST.get('username')
        p_word = request.POST.get('password')
        
        user = authenticate(request, username=u_name, password=p_word)
        
        if user is not None:
            login(request, user)
            if user.is_staff: 
                return redirect('/admin/') 
            else:
                return redirect('home')    
        else:
            return render(request, 'properties/login.html', {'error': 'Sai tài khoản hoặc mật khẩu!'})
            
    return render(request, 'properties/login.html')

GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or getattr(settings, "GROQ_API_KEY", None)
GROQ_CLIENT = None
if GROQ_API_KEY:
    GROQ_CLIENT = Groq(api_key=GROQ_API_KEY)

MODEL_PATH = 'bot_du_doan_nang_cap.pkl'
DATASET_MODEL = None

def load_dataset_model():
    global DATASET_MODEL
    if DATASET_MODEL is None and os.path.exists(MODEL_PATH):
        try:
            DATASET_MODEL = joblib.load(MODEL_PATH)
        except Exception as exc:
            print(f"Không tải được model dataset: {exc}")
    return DATASET_MODEL


def get_groq_reply(prompt):
    if not GROQ_CLIENT:
        raise RuntimeError("Chưa cấu hình API key Groq")
    
    try:
        completion = GROQ_CLIENT.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": "Bạn là một chuyên gia tư vấn bất động sản tại Việt Nam, nói chuyện một cách tự nhiên, thân thiện như người thật. Trả lời ngắn gọn, dễ hiểu, tập trung vào các vấn đề mua/bán/thuê nhà, phong thủy, luật đất đai."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.7,
            max_tokens=300,
        )
        return completion.choices[0].message.content.strip()
    except Exception as exc:
        raise RuntimeError(f"Lỗi kết nối Groq: {exc}")


def get_dataset_reply(user_message):
    model = load_dataset_model()
    if model is None:
        return None

    text = user_message.lower()
    import re
    # Trigger if message has price keywords OR (area units + number, for one-shot)
    price_keywords = ['giá', 'giá nhà', 'định giá', 'dự đoán giá', 'giá bao nhiêu', 'giá thế nào']
    has_price_keyword = any(keyword in text for keyword in price_keywords)
    has_area = bool(re.search(r'(\d+[\.,]?\d*)\s*(m2|m²|mét vuông|m)', text))
    if not (has_price_keyword or has_area):
        return None

    dien_tich = 60  # Mặc định 60m² nếu không có
    so_phong_ngu = 2
    so_phong_tam = 1
    khu_vực = 'Hà Nội'  # Fixed: added tone mark
    loai_nha = 'Nhà phố'
    vi_tri = 'Mặt tiền'
    nam_xay_dung = 2024

    # Giải thích: cố gắng trích xuất vài thông số từ câu hỏi
    import re
    dt_match = re.search(r'(\d+[\.,]?\d*)\s*(m2|m²|mét vuông|m)', text)
    if dt_match:
        dien_tich = float(dt_match.group(1).replace(',', '.'))

    pn_match = re.search(r'(\d+)\s*(phòng ngủ|pn|phòng)', text)
    if pn_match:
        so_phong_ngu = min(int(pn_match.group(1)), 8)
    
    pt_match = re.search(r'(\d+)\s*(phòng tắm|pt|toilet|wc)', text)
    if pt_match:
        so_phong_tam = min(int(pt_match.group(1)), 6)

    if 'hcm' in text or 'hồ chí minh' in text or 'sài gòn' in text:
        khu_vực = 'Hồ Chí Minh'  # Fixed: added tone mark
    elif 'hà nội' in text or 'hn' in text:
        khu_vực = 'Hà Nội'  # Fixed: added tone mark
    elif 'đà nẵng' in text or 'dn' in text:
        khu_vực = 'Đà Nẵng'  # Fixed: added tone mark

    # Chuẩn hóa loai_nha giống như train_bot.py
    if any(keyword in text for keyword in ['chung cư', 'căn hộ', 'phòng trọ']):
        loai_nha = 'Chung cư'
    elif any(keyword in text for keyword in ['biệt thự', 'nhà liền kề']):
        loai_nha = 'Biệt thự'
    elif any(keyword in text for keyword in ['đất']):
        loai_nha = 'Đất nền'
    elif any(keyword in text for keyword in ['nhà phố', 'nhà']):
        loai_nha = 'Nhà phố'

    if 'mặt tiền' in text:
        vi_tri = 'Mặt tiền'
    elif 'ngõ' in text or 'hẻm' in text:
        vi_tri = 'Trong ngõ'
    
    # Trích xuất năm xây dựng
    year_match = re.search(r'(năm\s*xây\s*dựng|xây\s*dựng|năm)\s*(\d{4})', text)
    if year_match:
        nam_xay_dung = int(year_match.group(2))
    else:
        # Nếu không có, thử tìm số 4 chữ số trong khoảng 1990-2026
        year_match2 = re.search(r'(\b(199\d|20[012]\d)\b)', text)
        if year_match2:
            nam_xay_dung = int(year_match2.group(1))

    # Không cần bắt buộc dien_tich nữa, dùng mặc định nếu không có
    # Nhưng vẫn thử tìm nếu có số đơn lẻ (không có m²)
    if dt_match is None:
        num_match = re.search(r'(\d+[\.,]?\d*)', text)
        if num_match:
            dien_tich = float(num_match.group(1).replace(',', '.'))

    df = pd.DataFrame([{
        'dien_tich': dien_tich,
        'so_phong_ngu': so_phong_ngu,
        'so_phong_tam': so_phong_tam,
        'khu_vực': khu_vực,
        'loai_nha': loai_nha,
        'vi_tri': vi_tri,
        'nam_xay_dung': nam_xay_dung,
    }])

    try:
        predicted_price = model.predict(df)[0]
        return (
            f"📊 Dự đoán giá nhà:\n"
            f"- Diện tích: {dien_tich}m²\n"
            f"- Phòng ngủ: {so_phong_ngu}\n"
            f"- Phòng tắm: {so_phong_tam}\n"
            f"- Khu vực: {khu_vực}\n"
            f"- Loại nhà: {loai_nha}\n"
            f"- Vị trí: {vi_tri}\n"
            f"- Năm xây dựng: {nam_xay_dung}\n"
            f"💰 Giá ước tính: {round(predicted_price,1):,} triệu VND"
        )
    except Exception as e:
        print(f"Lỗi dự đoán: {e}")
        return None


def build_fallback_reply(user_message):
    dataset_response = get_dataset_reply(user_message)
    if dataset_response:
        return dataset_response

    text = user_message.lower()

    # Chào hỏi
    if any(keyword in text for keyword in ["chào", "hi", "hello", "xin chào"]):
        return "👋 Chào bạn! Mình là trợ lý AI bất động sản, sẵn sàng giúp bạn về giá nhà, phong thủy hay lời khuyên mua/bán/thuê!"
    # Hỏi về năng lực
    if any(keyword in text for keyword in ["bạn làm được gì", "giúp được gì", "có thể làm gì"]):
        return "🤖 Mình có thể giúp bạn:\n- Dự đoán giá nhà dựa trên diện tích, khu vực\n- Tư vấn về phong thủy nhà ở\n- Lời khuyên về mua/bán/thuê bất động sản!"
    # Hỏi về giá/mua/bán/thuê/đầu tư
    if any(keyword in text for keyword in ["giá", "mua", "bán", "thuê", "đầu tư"]):
        return (
            "💡 Để dự đoán giá chính xác hơn, bạn cung cấp thêm thông tin như:\n"
            "- Diện tích (vd: 80m²)\n"
            "- Số phòng ngủ (vd: 3)\n"
            "- Khu vực (vd: Quận 7, Hồ Chí Minh)\n"
            "Ví dụ: 'Giá nhà 80m2 quận 7'"
        )
    # Phong thủy
    if any(keyword in text for keyword in ["phong thủy", "hướng", "mùi", "vượng"]):
        return "Với phong thủy, nên ưu tiên ánh sáng, thông thoáng, thoát khí và bố trí phòng ngủ hợp lý!"
    # Cảm ơn
    if any(keyword in text for keyword in ["cảm ơn", "thank you", "thanks"]):
        return "😊 Không có gì! Nếu cần giúp đỡ thêm, cứ hỏi mình nhé!"
    # Default
    return (
        "👋 Chào bạn! Mình là trợ lý AI bất động sản.\n"
        "Bạn có thể hỏi về:\n"
        "- Giá nhà (vd: 'giá nhà 80m2 quận 7')\n"
        "- Phong thủy nhà ở\n"
        "- Lời khuyên mua/bán/thuê"
    )


def extract_property_info(message, current_info=None):
    """Trích xuất thông tin bất động sản từ tin nhắn, cập nhật vào current_info"""
    if not current_info:
        current_info = {
            'dien_tich': None,
            'so_phong_ngu': None,
            'so_phong_tam': None,
            'khu_vực': None,  # Fixed: added tone mark
            'loai_nha': None,
            'vi_tri': None,
            'nam_xay_dung': None,
        }
    text = message.lower()
    import re
    
    # Trích xuất diện tích
    dt_match = re.search(r'(\d+[\.,]?\d*)\s*(m2|m²|mét vuông|m)', text)
    if dt_match:
        current_info['dien_tich'] = float(dt_match.group(1).replace(',', '.'))
    else:
        num_match = re.search(r'(\d+[\.,]?\d*)', text)
        if num_match:
            current_info['dien_tich'] = float(num_match.group(1).replace(',', '.'))
    
    # Số phòng ngủ
    pn_match = re.search(r'(\d+)\s*(phòng ngủ|pn|phòng)', text)
    if pn_match:
        current_info['so_phong_ngu'] = min(int(pn_match.group(1)), 8)
    # Số phòng tắm
    pt_match = re.search(r'(\d+)\s*(phòng tắm|pt|toilet|wc)', text)
    if pt_match:
        current_info['so_phong_tam'] = min(int(pt_match.group(1)), 6)
    
    # Khu vực (more keywords)
    if any(keyword in text for keyword in ['hcm', 'hồ chí minh', 'sài gòn', 'sg', 'tp hcm']):
        current_info['khu_vực'] = 'Hồ Chí Minh'  # Fixed: added tone mark
    elif any(keyword in text for keyword in ['hà nội', 'hn', 'thủ đô']):
        current_info['khu_vực'] = 'Hà Nội'  # Fixed: added tone mark
    elif any(keyword in text for keyword in ['đà nẵng', 'dn']):
        current_info['khu_vực'] = 'Đà Nẵng'  # Fixed: added tone mark
    
    # Loại nhà
    if any(keyword in text for keyword in ['chung cư', 'căn hộ', 'phòng trọ', 'ct']):
        current_info['loai_nha'] = 'Chung cư'
    elif any(keyword in text for keyword in ['biệt thự', 'nhà liền kề', 'bt']):
        current_info['loai_nha'] = 'Biệt thự'
    elif any(keyword in text for keyword in ['đất', 'đất nền']):
        current_info['loai_nha'] = 'Đất nền'
    elif any(keyword in text for keyword in ['nhà phố', 'nhà', 'np']):
        current_info['loai_nha'] = 'Nhà phố'
    
    # Vị trí
    if 'mặt tiền' in text or 'mt' in text:
        current_info['vi_tri'] = 'Mặt tiền'
    elif any(keyword in text for keyword in ['ngõ', 'hẻm', 'trong ngõ']):
        current_info['vi_tri'] = 'Trong ngõ'
    
    # Năm xây dựng
    year_match = re.search(r'(năm\s*xây\s*dựng|xây\s*dựng|năm)\s*(\d{4})', text)
    if year_match:
        current_info['nam_xay_dung'] = int(year_match.group(2))
    else:
        year_match2 = re.search(r'(\b(199\d|20[012]\d)\b)', text)
        if year_match2:
            current_info['nam_xay_dung'] = int(year_match2.group(1))
    
    return current_info

def get_missing_info(info):
    """Trả về trường thông tin còn thiếu (danh sách)"""
    required = ['dien_tich']
    missing = []
    if not info.get('dien_tich'):
        missing.append('dien_tich')
    return missing

def generate_conversational_prediction(info):
    """Tạo câu trả lời dự đoán giá theo kiểu trò chuyện"""
    # Điền mặc định cho các trường còn thiếu
    final_info = {
        'dien_tich': 60,
        'so_phong_ngu': 2,
        'so_phong_tam': 1,
        'khu_vực': 'Hà Nội',  # Fixed: added tone mark
        'loai_nha': 'Nhà phố',
        'vi_tri': 'Mặt tiền',
        'nam_xay_dung': 2024,
    }
    for key, value in info.items():
        if value:
            final_info[key] = value
    
    # Dự đoán giá
    model = load_dataset_model()
    if model is None:
        return "Xin lỗi, hiện tại hệ thống không thể dự đoán giá được. Vui lòng thử lại sau!"
    
    df = pd.DataFrame([final_info])
    try:
        predicted_price = model.predict(df)[0]
        return (
            f"Okay, dựa trên thông tin bạn cung cấp:\n"
            f"- Diện tích: {final_info['dien_tich']}m²\n"
            f"- Phòng ngủ: {final_info['so_phong_ngu']}\n"
            f"- Phòng tắm: {final_info['so_phong_tam']}\n"
            f"- Khu vực: {final_info['khu_vực']}\n"
            f"- Loại nhà: {final_info['loai_nha']}\n"
            f"- Vị trí: {final_info['vi_tri']}\n"
            f"- Năm xây dựng: {final_info['nam_xay_dung']}\n"
            f"\n"
            f"💰 Mình dự đoán giá khoảng {round(predicted_price,1):,} triệu VND nhé!"
        )
    except Exception as e:
        print(f"Lỗi dự đoán: {e}")
        return "Xin lỗi, mình không thể dự đoán giá được lúc này. Vui lòng thử lại sau!"

@csrf_exempt
def chat_tu_van(request):
    if request.method == 'POST':
        user_message = request.POST.get('message', '').strip()
        
        if not user_message:
            return JsonResponse({'reply': 'Vui lòng nhập câu hỏi.'})

        try:
            if 'chat_history' not in request.session:
                request.session['chat_history'] = []
            if 'chat_state' not in request.session:
                request.session['chat_state'] = {
                    'mode': 'normal',  # 'normal' hoặc 'collecting_info'
                    'property_info': {},
                }
            
            history = request.session['chat_history']
            state = request.session['chat_state']
            
            # Kiểm tra xem người dùng có muốn hỏi về giá không
            price_keywords = ['giá', 'giá nhà', 'định giá', 'dự đoán giá', 'giá bao nhiêu', 'giá thế nào']
            is_price_question = any(keyword in user_message.lower() for keyword in price_keywords)
            # Also treat messages with area (number + unit) as price-related
            import re
            has_area = bool(re.search(r'(\d+[\.,]?\d*)\s*(m2|m²|mét vuông|m)', user_message.lower()))
            if has_area:
                is_price_question = True
            
            if state['mode'] == 'collecting_info':
                # Kiểm tra xem tin nhắn có phải là trả lời thông tin hay không
                import re
                has_number = bool(re.search(r'\d+', user_message))
                if not has_number and not is_price_question:
                    # Không phải trả lời thông tin, reset về chế độ bình thường
                    state['mode'] = 'normal'
                    state['property_info'] = {}
                    # Xử lý như tin nhắn bình thường
                    if GROQ_CLIENT is None:
                        bot_reply = build_fallback_reply(user_message)
                    else:
                        try:
                            # Build full context with chat history
                            messages = [
                                {
                                    "role": "system",
                                    "content": "Bạn là một chuyên gia tư vấn bất động sản tại Việt Nam, nói chuyện một cách tự nhiên, thân thiện như người thật. Trả lời ngắn gọn, dễ hiểu, tập trung vào các vấn đề mua/bán/thuê nhà, luật đất đai, phong thủy. Nếu khách hàng hỏi về giá nhà, hãy khuyến khích họ cung cấp thông tin chi tiết như diện tích, vị trí để mình có thể giúp dự đoán."
                                }
                            ]
                            for chat in history:
                                messages.append({"role": "user", "content": chat['user']})
                                messages.append({"role": "assistant", "content": chat['bot']})
                            messages.append({"role": "user", "content": user_message})
                            
                            completion = GROQ_CLIENT.chat.completions.create(
                                model="llama-3.1-8b-instant",
                                messages=messages,
                                temperature=0.7,
                                max_tokens=300,
                            )
                            bot_reply = completion.choices[0].message.content.strip()
                            if not bot_reply:
                                bot_reply = build_fallback_reply(user_message)
                        except Exception as e:
                            print(f"Lỗi Groq: {e}")
                            bot_reply = build_fallback_reply(user_message)
                else:
                    # Đang thu thập thông tin, trích xuất thông tin mới
                    state['property_info'] = extract_property_info(user_message, state['property_info'])
                    missing = get_missing_info(state['property_info'])
                    
                    if not missing:
                        # Đủ thông tin, dự đoán và quay về chế độ bình thường
                        bot_reply = generate_conversational_prediction(state['property_info'])
                        state['mode'] = 'normal'
                        state['property_info'] = {}
                    else:
                        # Hỏi tiếp thông tin còn thiếu
                        if 'dien_tich' in missing:
                            bot_reply = "Bạn có thể cho mình biết diện tích của ngôi nhà bao nhiêu m² không?"
            elif is_price_question:
                # Người dùng hỏi về giá, bắt đầu thu thập thông tin
                state['property_info'] = extract_property_info(user_message)
                missing = get_missing_info(state['property_info'])
                
                if not missing:
                    bot_reply = generate_conversational_prediction(state['property_info'])
                    state['mode'] = 'normal'
                    state['property_info'] = {}
                else:
                    state['mode'] = 'collecting_info'
                    if 'dien_tich' in missing:
                        bot_reply = "Để dự đoán giá chính xác, bạn có thể cho mình biết diện tích của ngôi nhà bao nhiêu m² không?"
            else:
                # Chế độ bình thường: dùng Groq if available, else fallback
                if GROQ_CLIENT is None:
                    bot_reply = build_fallback_reply(user_message)
                else:
                    try:
                        messages = [
                            {
                                "role": "system",
                                "content": "Bạn là một chuyên gia tư vấn bất động sản tại Việt Nam, nói chuyện một cách tự nhiên, thân thiện như người thật. Trả lời ngắn gọn, dễ hiểu, tập trung vào các vấn đề mua/bán/thuê nhà, luật đất đai, phong thủy."
                            }
                        ]
                        for chat in history:
                            messages.append({"role": "user", "content": chat['user']})
                            messages.append({"role": "assistant", "content": chat['bot']})
                        messages.append({"role": "user", "content": user_message})
                        
                        completion = GROQ_CLIENT.chat.completions.create(
                            model="llama-3.1-8b-instant",
                            messages=messages,
                            temperature=0.7,
                            max_tokens=300,
                        )
                        bot_reply = completion.choices[0].message.content.strip()
                        if not bot_reply:
                            bot_reply = build_fallback_reply(user_message)
                    except Exception as e:
                        print(f"Lỗi Groq: {e}")
                        bot_reply = build_fallback_reply(user_message)
            
            # Lưu lịch sử chat
            history.append({'user': user_message, 'bot': bot_reply})
            if len(history) > 10:
                history.pop(0)
            
            # Cập nhật session
            request.session['chat_history'] = history
            request.session['chat_state'] = state
            request.session.modified = True
            
            return JsonResponse({'reply': bot_reply})
            
        except Exception as e:
            print(f"Lỗi AI: {str(e)}")
            # Reset state nếu lỗi
            if 'chat_state' in request.session:
                request.session['chat_state'] = {
                    'mode': 'normal',
                    'property_info': {},
                }
                request.session.modified = True
            fallback_reply = build_fallback_reply(user_message)
            return JsonResponse({'reply': fallback_reply})
            
    return JsonResponse({'error': 'Lỗi phương thức kết nối'})
def predict_price(request):
    if request.method == 'POST':
        # 1. Nhận các thông số từ Form giao diện HTML gửi lên
        dien_tich = float(request.POST.get('dien_tich', 0))
        so_phong_ngu = int(request.POST.get('so_phong_ngu', 1))
        so_phong_tam = int(request.POST.get('so_phong_tam', 1))
        khu_vuc = request.POST.get('khu_vuc', 'Hà Nội')
        loai_nha = request.POST.get('loai_nha', 'Nhà phố')
        vi_tri = request.POST.get('vi_tri', 'Mặt tiền')
        nam_xay_dung = int(request.POST.get('nam_xay_dung', 2025))

        # 2. Tạo DataFrame khớp HOÀN TOÀN với các thuộc tính bộ não AI mới đã học
        # Chú ý: Tên các cột ở đây phải giống hệt các cột tập lệnh train_bot.py vừa học!
        input_data = pd.DataFrame([{
            'dien_tich': dien_tich,
            'so_phong_ngu': so_phong_ngu,
            'so_phong_tam': so_phong_tam,
            'khu_vực': khu_vuc,    # Chữ 'vực' có dấu đúng chuẩn cấu hình học của Bot
            'loai_nha': loai_nha,
            'vi_tri': vi_tri,
            'nam_xay_dung': nam_xay_dung
        }])

        # 3. Nạp model
        bot_brain = load_dataset_model()
        
        if bot_brain:
            # AI thực hiện tính toán giá (Kết quả trả về đơn vị Triệu VND)
            predicted_price_raw = bot_brain.predict(input_data)[0]
            
            # --- TÍNH TOÁN CÁC TIÊU CHÍ HIỂN THỊ RA MÀN HÌNH ---
            estimated_price = round(predicted_price_raw, 1) 
            
            # Khoảng giá thấp nhất - cao nhất (Biên độ an toàn 8%)
            min_price = round(estimated_price * 0.92, 1)
            max_price = round(estimated_price * 1.08, 1)
            
            # Tính Đơn giá trên mỗi mét vuông (Giá / m²)
            price_per_m2 = round(estimated_price / dien_tich, 2) if dien_tich > 0 else 0
            
            # Phân loại phân khúc nhà dựa trên giá trị
            if estimated_price < 2000:
                segment = "Nhà giá rẻ (Phù hợp thu nhập trung bình)"
            elif 2000 <= estimated_price <= 6000:
                segment = "Nhà trung cấp (Phân khúc phổ thông phổ biến)"
            else:
                segment = "Nhà cao cấp (Bất động sản giá trị cao)"

            # Đóng gói dữ liệu để truyền ra file hiển thị HTML
            context = {
                'estimated_price': f"{estimated_price:,} Triệu VND",
                'min_price': f"{min_price:,} Triệu VND",
                'max_price': f"{max_price:,} Triệu VND",
                'price_per_m2': f"{price_per_m2:,} Triệu/m²",
                'segment': segment,
                'input_stats': {
                    'dien_tich': dien_tich,
                    'khu_vuc': khu_vuc,
                    'loai_nha': loai_nha
                }
            }
            return render(request, 'properties/predict_result.html', context)
        else:
            return render(request, 'properties/predict_result.html', {'error': 'Hệ thống chưa nạp được file bot_du_doan_nang_cap.pkl!'})

    return render(request, 'properties/predict.html')

# 5. Hàm tạo nhà mới
@login_required
def property_create(request):
    if request.method == 'POST':
        form = PropertyForm(request.POST, request.FILES)
        if form.is_valid():
            property = form.save(commit=False)
            property.nguoi_dang = request.user
            property.save()
            return redirect('property_detail', pk=property.pk)
    else:
        form = PropertyForm()
    return render(request, 'properties/property_form.html', {'form': form})

# 6. Hàm sửa nhà
@login_required
def property_edit(request, pk):
    property = get_object_or_404(Property, pk=pk)
    if request.user != property.nguoi_dang and not request.user.is_staff:
        return redirect('home')  # Không cho phép sửa nếu không phải người đăng hoặc admin
    if request.method == 'POST':
        form = PropertyForm(request.POST, request.FILES, instance=property)
        if form.is_valid():
            form.save()
            return redirect('property_detail', pk=property.pk)
    else:
        form = PropertyForm(instance=property)
    return render(request, 'properties/property_form.html', {'form': form})

# 7. Hàm xóa nhà
@login_required
def property_delete(request, pk):
    property = get_object_or_404(Property, pk=pk)
    if request.user != property.nguoi_dang and not request.user.is_staff:
        return redirect('home')
    if request.method == 'POST':
        property.delete()
        return redirect('home')
    return render(request, 'properties/property_confirm_delete.html', {'property': property})
