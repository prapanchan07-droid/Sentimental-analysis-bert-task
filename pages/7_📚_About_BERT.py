import streamlit as st

import ui

ui.header("About BERT", "The ideas behind this application, in plain language.")

st.subheader("What is NLP?")
st.write("Natural Language Processing is the field that lets computers work with human language: "
         "translation, search, question answering and, as here, sentiment classification.")
st.subheader("What is a Transformer?")
st.write("A Transformer is a neural network built from stacked layers of self-attention and small "
         "feed-forward networks, with residual connections and layer normalisation. Unlike a recurrent "
         "network it looks at all words of a sentence at once.")
st.subheader("What is self-attention?")
st.write("For every token, the model builds a query, a key and a value vector. Comparing the query with "
         "all keys gives weights that say how much each other token matters; the token's new representation "
         "is the weighted sum of the values. Several heads do this in parallel, each free to track a "
         "different relationship, such as which word “not” modifies.")
st.latex(r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V")
st.subheader("What is BERT?")
st.write("BERT (Bidirectional Encoder Representations from Transformers) is a Transformer encoder that "
         "was pre-trained on large amounts of text by predicting hidden words and whether one sentence "
         "follows another. Because it reads both left and right context, “bank” gets a different "
         "representation in “river bank” and “bank account”. This project uses bert-base-uncased: "
         "12 layers, 12 heads, hidden size 768.")
st.subheader("What is tokenization?")
st.write("Text is split into WordPiece tokens from a vocabulary of about 30,000 entries; rare words break "
         "into pieces. [CLS] marks the start, [SEP] the end. Shorter texts in a batch are padded, long ones "
         "truncated, and an attention mask tells the model to ignore padding.")
st.subheader("What is fine-tuning?")
st.write("A new three-class layer is added on top of the pre-trained encoder, and the whole network is "
         "trained on labelled tweets with a small learning rate, so it keeps its language knowledge while "
         "learning the task.")
st.subheader("How does BERT classify sentiment?")
st.write("The final vector of the [CLS] token summarises the input. It passes through a pooling layer, "
         "dropout and a linear layer that gives three scores; softmax turns them into probabilities, "
         "and the largest one is the prediction.")

st.subheader("Architecture")
st.graphviz_chart("""
digraph { rankdir=TB; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#2a78d6", fontname="Helvetica", width=3.6];
  edge [color="#8a8880"];
  t [label="Text: \\"not bad at all\\""];
  k [label="Tokens: [CLS] not bad at all [SEP]"];
  e [label="Token + position + segment embeddings"];
  l [label="12 × Transformer encoder layer\\n(multi-head self-attention, feed-forward)"];
  c [label="[CLS] vector (768) → pooler → dropout"];
  h [label="Linear layer (768 → 3) + softmax"];
  o [label="Negative / Neutral / Positive"];
  t -> k -> e -> l -> c -> h -> o;
}
""")
