import os
import customtkinter as ctk
import openvino_genai as ov_genai

# 1. 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model_npu")

# UI 설정
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("Ultra 7 Local AI English Teacher")
app.geometry("600x600")

pipe = None
current_device = None

def load_model():
    global pipe, current_device
    output_box.configure(state="normal")
    output_box.delete("1.0", "end")
    output_box.insert("end", "🤖 엔진 최적화 및 NPU 시동 중...\n")
    output_box.insert("end", "(최초 실행 시 30초~1분 정도 소요될 수 있습니다)\n\n")
    output_box.configure(state="disabled")
    app.update()
    
    # NPU 최적화 설정
    npu_config = {
        "CACHE_DIR": os.path.join(BASE_DIR, "npu_cache"),  # 캐시 디렉토리 지정
        "NPU_USE_SPLIT_COMPILE": "YES",
        "PERFORMANCE_HINT": "LATENCY"  # 응답 속도 최적화
    }
    
    try:
        # NPU 우선 시도
        output_box.configure(state="normal")
        output_box.insert("end", "🔄 NPU 컴파일 시작...\n")
        output_box.configure(state="disabled")
        app.update()
        
        pipe = ov_genai.LLMPipeline(MODEL_DIR, "NPU", npu_config)
        current_device = "NPU"
        
        output_box.configure(state="normal")
        output_box.insert("end", "✅ NPU 로드 성공! 현재 NPU 가속 모드입니다.\n")
        output_box.insert("end", f"📁 캐시 위치: {npu_config['CACHE_DIR']}\n")
        
    except Exception as e:
        output_box.configure(state="normal")
        output_box.insert("end", f"⚠️ NPU 로드 실패:\n{str(e)[:120]}...\n\n")
        output_box.insert("end", "🔄 CPU 모드로 자동 전환하여 실행합니다.\n")
        output_box.configure(state="disabled")
        app.update()
        
        try:
            # CPU로 우회
            pipe = ov_genai.LLMPipeline(MODEL_DIR, "CPU")
            current_device = "CPU"
            output_box.configure(state="normal")
            output_box.insert("end", "✅ CPU 모드 로드 완료\n")
            
        except Exception as cpu_error:
            output_box.configure(state="normal")
            output_box.insert("end", f"❌ CPU 로드도 실패했습니다:\n{str(cpu_error)}\n")
            output_box.insert("end", "\n모델 파일을 확인해주세요.\n")
            output_box.configure(state="disabled")
            return
    
    output_box.insert("end", "------------------------------------------\n")
    output_box.configure(state="disabled")
    btn.configure(state="normal", text="영어 문장 첨삭받기")

def get_feedback():
    if pipe is None:
        output_box.configure(state="normal")
        output_box.delete("1.0", "end")
        output_box.insert("1.0", "⚠️ 모델이 로드되지 않았습니다.")
        output_box.configure(state="disabled")
        return
        
    user_input = input_box.get().strip()
    if not user_input: 
        output_box.configure(state="normal")
        output_box.delete("1.0", "end")
        output_box.insert("1.0", "💡 영어 문장을 입력해주세요.")
        output_box.configure(state="disabled")
        return
    
    btn.configure(state="disabled", text=f"AI가 생각 중... ({current_device})")
    output_box.configure(state="normal")
    output_box.delete("1.0", "end")
    output_box.insert("1.0", "🤔 분석 중...\n")
    output_box.configure(state="disabled")
    app.update()

    # TinyLlama 전용 프롬프트
    prompt = (
        f"<|system|>\n"
        f"You are a helpful English teacher. Correct the grammar and explain simply.</s>\n"
        f"<|user|>\n{user_input}</s>\n"
        f"<|assistant|>\n"
    )
    
    try:
        # 텍스트 생성
        result = pipe.generate(
            prompt, 
            max_new_tokens=200,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
        
        # 불필요한 태그 제거
        result = result.replace("<|assistant|>", "").strip()
        
        output_box.configure(state="normal")
        output_box.delete("1.0", "end")
        output_box.insert("1.0", f"📝 입력: {user_input}\n\n")
        output_box.insert("end", f"🎓 AI 첨삭 ({current_device}):\n{result}")
        output_box.configure(state="disabled")
        
    except Exception as e:
        output_box.configure(state="normal")
        output_box.delete("1.0", "end")
        output_box.insert("1.0", f"❌ 생성 중 오류 발생:\n{str(e)}")
        output_box.configure(state="disabled")
    
    btn.configure(state="normal", text="영어 문장 첨삭받기")

# --- UI 레이아웃 ---
title_label = ctk.CTkLabel(
    app, 
    text="Local NPU English Teacher", 
    font=("Arial", 24, "bold")
)
title_label.pack(pady=(30, 10))

sub_label = ctk.CTkLabel(
    app, 
    text="인터넷 연결 없이 NPU로 작동합니다", 
    font=("Arial", 12)
)
sub_label.pack(pady=(0, 20))

input_box = ctk.CTkEntry(
    app, 
    width=500, 
    height=45, 
    placeholder_text="수정하고 싶은 영어 문장을 입력하세요 (예: He don't like apple)"
)
input_box.pack(pady=10)

# Enter 키로 실행
input_box.bind("<Return>", lambda e: get_feedback() if btn.cget("state") == "normal" else None)

btn = ctk.CTkButton(
    app, 
    text="엔진 로딩 중...", 
    command=get_feedback, 
    state="disabled", 
    font=("Arial", 15, "bold"), 
    height=40
)
btn.pack(pady=10)

output_box = ctk.CTkTextbox(
    app, 
    width=550, 
    height=300, 
    font=("Malgun Gothic", 13), 
    border_width=2,
    wrap="word"  # 단어 단위 줄바꿈
)
output_box.pack(pady=20)
output_box.configure(state="disabled")

# UI 실행 후 모델 로드 시작
app.after(500, load_model)
app.mainloop()