import torch
from models.baselines import chembert, model, tokenizer


#out = model(**tokenizer('CCO',return_tensors='pt')) #pt cuz pytorch

#print(type(out))
#print(out.keys())
#print(out.last_hidden_state.shape)  1,5,384
#print(out.last_hidden_state)        thus one 384 vecotor per token, CCO = 5 tokens
#print(out.pooler_output.shape)      1,384
#print(out.pooler_output)            bunch of numbers output of the nn from the attenction head, gives out vector from all of the CCO tokens, as attencion should            
#pooler output of random weights?

out = chembert('CCO')
print(out)
outp = model(**out)
print(outp)