import os
import customtkinter as ctk
import openvino_genai as ov_genai

# 1. 경로 설정 (파일 위치를 자동으로 찾습니다)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model_npu")

app = ctk.CTk()
app.title("울트라 7 로컬 영어 선생님 (CPU Mode)")
app.geometry("600x550")

pipe = None

def load_model():
    global pipe
    output_box.configure(state="normal")
    
    # 모델 파일 존재 여부 체크
    xml_path = os.path.join(MODEL_DIR, "openvino_model.xml")
    if not os.path.exists(xml_path):
        output_box.insert("end", "에러: model_npu 폴더에 모델 파일이 없습니다!\n")
        return

    output_box.insert("end", "엔진 로드 중... (CPU 모드는 매우 안정적입니다)\n")
    app.update()
    
    try:
        # 장치를 CPU로 고정하여 에러 방지
        pipe = ov_genai.LLMPipeline(MODEL_DIR, device="CPU")
        output_box.insert("end", "로딩 완료! 문장을 입력하고 버튼을 누르세요.\n")
    except Exception as e:
        output_box.insert("end", f"로드 실패: {e}\n")
    
    output_box.configure(state="disabled")
    btn.configure(state="normal", text="영어 첨삭 시작")

def get_feedback():
    user_input = input_box.get()
    if not user_input.strip(): return
    
    btn.configure(state="disabled", text="생각 중...")
    output_box.configure(state="normal")
    output_box.delete("1.0", "end")
    app.update()

    # Phi-2 모델에 최적화된 프롬프트
    prompt = f"Instruct: Correct the following English sentence and give a brief reason: '{user_input}'\nOutput:"
    
    # 결과 생성
    result = pipe.generate(prompt, max_new_tokens=150)
    
    output_box.insert("1.0", f"결과:\n{result}")
    output_box.configure(state="disabled")
    btn.configure(state="normal", text="영어 첨삭 시작")

# --- UI 레이아웃 ---
label = ctk.CTkLabel(app, text="Local AI English Teacher", font=("Arial", 22, "bold"))
label.pack(pady=20)

input_box = ctk.CTkEntry(app, width=500, height=40, placeholder_text="수정하고 싶은 문장을 입력하세요...")
input_box.pack(pady=10)

btn = ctk.CTkButton(app, text="엔진 로딩 중...", command=get_feedback, state="disabled")
btn.pack(pady=10)

output_box = ctk.CTkTextbox(app, width=550, height=300, font=("Malgun Gothic", 14))
output_box.pack(pady=20)

# 실행 시 모델 로드 시작
app.after(100, load_model)
app.mainloop()