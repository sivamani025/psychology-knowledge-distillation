from transformers import AutoTokenizer

teacher = AutoTokenizer.from_pretrained(
    "models/m1_teacher_sft",
    trust_remote_code=True
)

student = AutoTokenizer.from_pretrained(
    "models/m2_student_sft",
    trust_remote_code=True
)

teacher_vocab = teacher.get_vocab()
student_vocab = student.get_vocab()

print("Teacher vocabulary size:", len(teacher_vocab))
print("Student vocabulary size:", len(student_vocab))
print("Identical token mappings:", teacher_vocab == student_vocab)
print("Teacher special tokens:", teacher.special_tokens_map)
print("Student special tokens:", student.special_tokens_map)
print("Teacher chat template available:", teacher.chat_template is not None)
print("Student chat template available:", student.chat_template is not None)
