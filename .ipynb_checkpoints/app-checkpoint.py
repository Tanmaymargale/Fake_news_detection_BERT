{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "4d83f2a8-1628-4e4b-9f7c-369eb385034a",
   "metadata": {},
   "outputs": [
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "C:\\Users\\ADMIN\\anaconda3\\envs\\fake_news_bert_env\\lib\\site-packages\\tqdm\\auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html\n",
      "  from .autonotebook import tqdm as notebook_tqdm\n"
     ]
    }
   ],
   "source": [
    "from fastapi import FastAPI\n",
    "from pydantic import BaseModel\n",
    "from typing import List\n",
    "import torch\n",
    "import shap"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "c6baf512-8baf-4399-8f13-cb783503cf7f",
   "metadata": {},
   "outputs": [],
   "source": [
    "from transformers import AutoModelForSequenceClassification, AutoTokenizer\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "9ccf5f2b-0b1f-44a2-94dc-bcff1a1241c5",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "DistilBertForSequenceClassification(\n",
       "  (distilbert): DistilBertModel(\n",
       "    (embeddings): Embeddings(\n",
       "      (word_embeddings): Embedding(30522, 768, padding_idx=0)\n",
       "      (position_embeddings): Embedding(512, 768)\n",
       "      (LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True)\n",
       "      (dropout): Dropout(p=0.1, inplace=False)\n",
       "    )\n",
       "    (transformer): Transformer(\n",
       "      (layer): ModuleList(\n",
       "        (0-5): 6 x TransformerBlock(\n",
       "          (attention): DistilBertSdpaAttention(\n",
       "            (dropout): Dropout(p=0.1, inplace=False)\n",
       "            (q_lin): Linear(in_features=768, out_features=768, bias=True)\n",
       "            (k_lin): Linear(in_features=768, out_features=768, bias=True)\n",
       "            (v_lin): Linear(in_features=768, out_features=768, bias=True)\n",
       "            (out_lin): Linear(in_features=768, out_features=768, bias=True)\n",
       "          )\n",
       "          (sa_layer_norm): LayerNorm((768,), eps=1e-12, elementwise_affine=True)\n",
       "          (ffn): FFN(\n",
       "            (dropout): Dropout(p=0.1, inplace=False)\n",
       "            (lin1): Linear(in_features=768, out_features=3072, bias=True)\n",
       "            (lin2): Linear(in_features=3072, out_features=768, bias=True)\n",
       "            (activation): GELUActivation()\n",
       "          )\n",
       "          (output_layer_norm): LayerNorm((768,), eps=1e-12, elementwise_affine=True)\n",
       "        )\n",
       "      )\n",
       "    )\n",
       "  )\n",
       "  (pre_classifier): Linear(in_features=768, out_features=768, bias=True)\n",
       "  (classifier): Linear(in_features=768, out_features=2, bias=True)\n",
       "  (dropout): Dropout(p=0.2, inplace=False)\n",
       ")"
      ]
     },
     "execution_count": 7,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n",
    "\n",
    "MODEL_PATH = \"C:/Users/ADMIN/DSML34/DL/BERT_project/fake_news_model\"\n",
    "tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)\n",
    "model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)\n",
    "model.to(device)\n",
    "model.eval()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "5543726d-135e-4da9-b048-0771091053db",
   "metadata": {},
   "outputs": [],
   "source": [
    "def predict_fn(texts):\n",
    "    if isinstance(texts, str):\n",
    "        texts = [texts]\n",
    "    elif isinstance(texts, list):\n",
    "        texts = [str(t) for t in texts]\n",
    "    else:\n",
    "        texts = [str(texts)]\n",
    "    \n",
    "    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors=\"pt\")\n",
    "    inputs = {k: v.to(device) for k, v in inputs.items()}\n",
    "    \n",
    "    with torch.no_grad():\n",
    "        outputs = model(**inputs)\n",
    "        probs = torch.softmax(outputs.logits, dim=-1)\n",
    "    \n",
    "    return probs.cpu().numpy()\n",
    "\n",
    "explainer = shap.Explainer(predict_fn, tokenizer, output_names=[\"Real\", \"Fake\"])\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "3a4f11a0-7335-4a22-8297-5e0a08b23b6e",
   "metadata": {},
   "outputs": [],
   "source": [
    "app = FastAPI(title=\"Fake News Detection API\")\n",
    "\n",
    "class TextRequest(BaseModel):\n",
    "    texts: List[str]\n",
    "\n",
    "@app.post(\"/predict\")\n",
    "def predict(request: TextRequest):\n",
    "    probs = predict_fn(request.texts)\n",
    "    results = [{\"text\": t, \"real_prob\": float(p[0]), \"fake_prob\": float(p[1])} \n",
    "               for t, p in zip(request.texts, probs)]\n",
    "    return {\"predictions\": results}\n",
    "\n",
    "@app.post(\"/explain\")\n",
    "def explain(request: TextRequest):\n",
    "    text = request.texts[0]  # SHAP explain one example at a time\n",
    "    shap_values = explainer([text])\n",
    "    \n",
    "    # Convert SHAP values to simple dictionary for API\n",
    "    explanation = {\n",
    "        \"text\": text,\n",
    "        \"values\": shap_values[0].values.tolist(),\n",
    "        \"tokens\": shap_values[0].data.tolist(),\n",
    "        \"base_value\": shap_values[0].base_values.tolist()\n",
    "    }\n",
    "    return {\"explanation\": explanation}\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cc431e88-a57e-49a3-9ebc-a42000259a8f",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python (fake_news_bert_env)",
   "language": "python",
   "name": "fake_news_bert_env"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.9.25"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
