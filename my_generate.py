# Install dependencies
# !pip install transformers accelerate safetensors --quiet

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pdb


def format_prompt(system_prompt, user_input):
    return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_input}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

# Load the LLaMA 2 Chat model (must have access via Hugging Face)
model_name = "meta-llama/Llama-3.2-1B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

# Set pad token (required)
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.pad_token_id


# Generate a response
def generate_response_pat(system_prompt, user_input, max_new_tokens=1024, temperature=0.7):
    prompt = format_prompt(system_prompt, user_input)
    # pdb.set_trace()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, temperature=temperature, do_sample=False)
    response = tokenizer.decode(outputs[0])
    
    # Extract only the assistant's reply
    # pdb.set_trace()
    reply = response.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip()
    return reply

def generate_response_doc(system_prompt, user_input, max_new_tokens=1024, temperature=0.7):
    prompt = format_prompt(system_prompt, user_input)
    inputs = tokenizer(prompt, return_tensors="pt").to(model_pat.device)
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, temperature=temperature)
    response = tokenizer.decode(outputs[0])
    
    # Extract only the assistant's reply
    # pdb.set_trace()
    reply = response.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip()
    return reply

# # Example: single-turn persona interaction
# persona = "A 51-year-old black female diagnosed with PTLD in latter half of 2007.  You presented with symptoms of increasing adenopathy, abdominal pain, weight loss, and anorexia.  You did not seek medical attention immediately.  You were finally hospitalized by the renal transplant service and underwent a lymph node biopsy in the groin, which showed diagnosis of large cell lymphoma.  You were discussed at the hematopathology conference.  Chemotherapy with rituximab plus cyclophosphamide, daunorubicin, vincristine, and prednisone was started.  First cycle of chemotherapy was complicated by sepsis despite growth factor support.  You also appeared to have become disoriented either secondary to sepsis or steroid therapy. The patient has received 5 cycles of chemotherapy to date.  You did not keep your appointment for a PET scan after 3 cycles because you were not feeling well.  Your therapy has been interrupted for infection related to squamous cell cancer, skin surgery as well as complaints of chest infection. The patient is here for the sixth and final cycle of chemotherapy.  You states you feel well.  You deny any nausea, vomiting, cough, shortness of breath, chest pain or fatigue.  You deny any tingling or numbness in your fingers.  Review of systems is otherwise entirely negative. Performance status on the ECOG scale is 1."


# first_doctor_message = "Good afternoon. My chart here says that you are a fifty one year old white male, is that correct?"
# first_patient_message = "Good afternoon, doctor. Yes, all of that is correct."
# second_doctor_message="Great, thank you. Please, walk me through the history of your symptoms, when did everything begin. "
# second_patient_message=" Well, I was diagnosed with P T L D towards the end of two thousand seven."
# third_doctor_message="What symptoms were you experiencing?"
# third_patient_message="I had swollen lymph nodes, stomach pain, I was losing a lot of weight, and I wasn't really eating."


# messages_list=[first_doctor_message, second_doctor_message, third_doctor_message]
# all_messages_list=[first_doctor_message, first_patient_message, second_doctor_message, second_patient_message, third_doctor_message, third_patient_message]
# for i in range(len(messages_list)):
#     previous_messages = "\n".join(all_messages_list[:i*2])
#     pdb.set_trace()
#     response = generate_response_pat(persona, previous_messages + "\n".join( [all_messages_list[i*2]]))
#     print("Assistant:", response.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip())
#     messages_list.append(response.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip())