# 2. IMPORT LIBRARIES
import os
import gradio as gr
from pypdf import PdfReader
from google import genai

# 3. GEMINI API CONFIGURATION

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3.5-flash-lite"

# 4. EXTRACT TEXT FROM PDF RESUME
def extract_resume_text(pdf_file):

    if pdf_file is None:
        raise ValueError("Please upload your resume PDF.")

    reader = PdfReader(pdf_file)

    if reader.is_encrypted:
        raise ValueError("Please upload an unlocked PDF.")

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    if not text.strip():
        raise ValueError(
            "No readable text found. Please upload a text-based PDF."
        )

    return text[:20000]


# 5. GEMINI AI RESPONSE FUNCTION
def ask_gemini(prompt):

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text


# 6. RESUME ANALYSIS
def analyze_resume(resume_text):

    prompt = f"""
    You are an expert AI Resume Analyzer and Career Advisor.

    Analyze the following resume carefully.

    RESUME:
    {resume_text}

    Provide the analysis in Markdown format.

    Include:

    1. Candidate Profile
    2. Educational Background
    3. Technical Skills
    4. Programming Languages
    5. Projects and Experience
    6. Strengths
    7. Areas for Improvement
    8. Suggested Job Roles
    9. Resume Improvement Suggestions

    Important:
    - Do not invent qualifications or experience.
    - Clearly mention information that is missing.
    - Give practical recommendations.
    """

    return ask_gemini(prompt)


# 7. JOB ROLE MATCHING
def match_job_role(resume_text, job_role):

    prompt = f"""
    You are an AI Job Matching Assistant.

    Analyze the candidate's resume against the target job role.

    TARGET JOB ROLE:
    {job_role}

    RESUME:
    {resume_text}

    Provide:

    1. Job Role Overview
    2. Relevant Skills Found in Resume
    3. Matching Skills
    4. Missing Skills
    5. Relevant Projects or Experience
    6. Areas to Improve
    7. Practical Recommendations
    8. Suggested Next Steps

    Give a match score out of 100 only as an approximate
    AI-generated estimate, not a validated hiring score.

    Do not invent candidate experience or qualifications.
    Format the response using Markdown.
    """

    return ask_gemini(prompt)


# 8. PERSONALIZED LEARNING ROADMAP
def generate_roadmap(resume_text, job_role):

    prompt = f"""
    You are an AI Career Roadmap Generator.

    Create a personalized learning roadmap for this candidate.

    TARGET JOB ROLE:
    {job_role}

    CANDIDATE RESUME:
    {resume_text}

    Generate a structured 12-week roadmap.

    Include:

    1. Current Skill Assessment
    2. Skills to Learn
    3. Week-by-Week Learning Plan
    4. Recommended Practice Activities
    5. Mini Projects
    6. One Major Portfolio Project
    7. Final Preparation Checklist

    Keep the roadmap realistic and beginner-friendly
    where appropriate.

    Format using Markdown tables and headings.
    """

    return ask_gemini(prompt)


# 9. GENERATE INTERVIEW QUESTIONS
def generate_interview_questions(resume_text, job_role):

    prompt = f"""
    You are an experienced technical interviewer.

    Generate interview questions based on the candidate's
    resume and target job role.

    JOB ROLE:
    {job_role}

    RESUME:
    {resume_text}

    Generate:

    - 5 Technical Questions
    - 3 Project-Based Questions
    - 3 HR Questions
    - 2 Scenario-Based Questions

    Include short guidance on what a good answer should cover.

    Do not assume experience that is not in the resume.
    Format using Markdown.
    """

    return ask_gemini(prompt)


# 10. MAIN APPLICATION FUNCTION
def run_career_assistant(pdf_file, job_role):

    if pdf_file is None:
        raise gr.Error("Please upload your resume PDF.")

    if not job_role or not job_role.strip():
        raise gr.Error("Please enter your target job role.")

    try:
        resume_text = extract_resume_text(pdf_file)

        analysis = analyze_resume(resume_text)

        matching = match_job_role(
            resume_text,
            job_role.strip()
        )

        roadmap = generate_roadmap(
            resume_text,
            job_role.strip()
        )

        questions = generate_interview_questions(
            resume_text,
            job_role.strip()
        )

        return (
            "### Resume Analysis\n\n" + analysis,
            "### Job Role Matching\n\n" + matching,
            "### Personalized Learning Roadmap\n\n" + roadmap,
            "### Interview Preparation\n\n" + questions
        )

    except gr.Error:
        raise

    except Exception as e:
        raise gr.Error(
            f"Something went wrong: {str(e)}"
        )


# 11. GRADIO USER INTERFACE
custom_css = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
}

#main-title {
    text-align: center;
}

#main-description {
    text-align: center;
    font-size: 16px;
}
"""

with gr.Blocks(
    theme=gr.themes.Soft(),
    css=custom_css,
    title="AI Career Assistant"
) as demo:

    gr.Markdown(
        """
        # 🤖 AI Career Assistant
        """,
        elem_id="main-title"
    )

    gr.Markdown(
        """
        Upload your resume, discover your career opportunities,
        identify skill gaps, and prepare for your dream job
        using Generative AI.
        """,
        elem_id="main-description"
    )

    gr.Markdown("---")

    with gr.Row():

        resume_input = gr.File(
            label="📄 Upload Your Resume (PDF)",
            file_types=[".pdf"],
            type="filepath"
        )

        job_role_input = gr.Textbox(
            label="🎯 Target Job Role",
            placeholder="Example: Python Developer, AI Engineer..."
        )

    generate_button = gr.Button(
        "🚀 Analyze My Career",
        variant="primary",
        size="lg"
    )

    gr.Markdown("---")

    with gr.Tabs():

        with gr.Tab("📄 Resume Analysis"):
            analysis_output = gr.Markdown()

        with gr.Tab("🎯 Job Matching"):
            matching_output = gr.Markdown()

        with gr.Tab("📚 Learning Roadmap"):
            roadmap_output = gr.Markdown()

        with gr.Tab("🎤 Interview Preparation"):
            questions_output = gr.Markdown()

    generate_button.click(
        fn=run_career_assistant,
        inputs=[
            resume_input,
            job_role_input
        ],
        outputs=[
            analysis_output,
            matching_output,
            roadmap_output,
            questions_output
        ]
    )

    gr.Markdown(
        """
        ---
        **Built with ❤️ using Python, Google Gemini API and Gradio**

        AI Career Assistant | Generative AI Project
        """
    )


# 12. LAUNCH APPLICATION
print("AI Career Assistant is starting...")

PORT = int(os.environ.get("PORT", 10000))

demo.launch(
    server_name="0.0.0.0",
    server_port=PORT,
    debug=True
)
