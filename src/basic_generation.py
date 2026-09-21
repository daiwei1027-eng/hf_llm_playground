from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
Model_name="Qwen/Qwen2.5-0.5B-Instruct"
def main():
    tokenizer = AutoTokenizer.from_pretrained(Model_name)
    model=AutoModelForCausalLM.from_pretrained(Model_name)
    generation_config=GenerationConfig(max_new_tokens=50,do_sample=True,top_p=0.95,T=0.5)
    prompt=("Explain transformer in one sentence")
    inputs=tokenizer(prompt,return_tensors="pt")
    model_output=model.generate(**inputs,generation_config=generation_config)
    result=tokenizer.decode(model_output[0],skip_special_tokens=True)
    print(result)
    print(type(tokenizer))
    print(type(model))
    print(type(model.config))
    print(model.__class__.__mro__)
if __name__=="__main__":
    main()