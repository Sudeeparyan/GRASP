Here is the complete content of the **RAG HUB** document converted into a clean Markdown format. I have preserved all text, author details, architectural descriptions, and references.

---

RAG HUB - A Comprehensive Guide to Build an AI Architecture 

**Authors:**

* 
**Suvardhan Dileep Gaddameedi** 


* Department of Electrical and Electronics Engineering, National Institute of Technology Calicut, India 


* Email: `gaddameedi_b210876ee@nitc.ac.in` 




* 
**Sudeep Aryan** 


* Research and Development in Generative AI, Bengaluru, India 


* Email: `sudeeparyang@gmail.com` 





---

## Abstract

The Retrieval-Augmented Generation (RAG) HUB framework introduces a visionary, streamlined approach to simplify AI development by addressing complex challenges that often dissuade new developers. The unique selling point of RAG HUB lies in its question-driven methodology utilizing the libraries provided by robust frameworks such as LangChain and LlamaIndex. This methodology allows users with varying expertise to create efficient AI architectures that are tailored to their use case with tailored prompts.

For instance, developers working on creating chatbots or retrieving data can progressively follow a structured path from broad problem statements like a chatbot with SharePoint-stored data to niche-specific solution-based choices. Thus, it allows for the removal of trial and error, enabling faster and more precise solutions. RAG HUB uses dynamic filtering, decision tree logic, and an extensive repository of validated techniques to concentrate the development process across various AI tasks, from data ingestion to embedding and retrieval.

The framework eliminates irrelevant methods as developers navigate through guided queries, ensuring that only the most applicable techniques remain. This segmented strategy proves to be optimal in all ways of implementation adapting itself to real-time the ever-evolving requirements and also in reducing the learning curve and time invested in modeling advanced AI frameworks. Further enhancements include automating the process from problem statement input and real-time user feedback aiming to make RAG HUB more responsive and intuitive, thereby solidifying its role as an imperative tool in the rapidly changing AI realm.

**Index Terms:** Retrieval-Augmented Generation, LangChain, LlamaIndex.

---

I. INTRODUCTION 

For new developers, understanding each model and technique for solving a specific task is challenging. In this paper, we propose RAG HUB: which aims to simplify this process by adding a question-driven approach. This guides developers through structured problem-solving rather than requiring extensive pre-knowledge or forcing developers to experiment with numerous modules.

RAG HUB paves the way for developers to take questions in line with their projects objectives and reduce the number of guesses involved in producing the answers. It does this by dividing the questions into precise sequential ones, reducing misunderstanding and increasing productivity. Thus, the focus is on creating quality solutions rather than investing time in thorough research.

Having knowledge of AI's history and development is imperative before delving into the specifics of RAG HUB as this would help in clarifying its necessities.

A. Foundations of Artificial Intelligence 

The discipline of Artificial Intelligence sprung from the notion that machines one day could execute tasks that would require human-like thinking, thus enabling computer systems to replicate cognitive abilities such as learning, comprehension, decision-making, and creativity. The current day and age facilitate the automation of complex tasks with AI that would normally require human intelligence.

Machine learning models identify patterns, predict, and generate insights through algorithms, ultimately achieving more accurate results without human intervention. There are different types of machine learning, each suitable for different data and tasks.

* 
**Supervised Learning:** A technique in which models are trained on already labeled data, that is, each input comes with a specific output or target. This helps the model understand how to recognize patterns and predict the correct outcome when faced with new data. For example, if a model with different fruits, like apples and bananas, is shown, as well as oranges, it learns to spot important features like shape and color. With this knowledge, it can then sort and identify new fruits the way it was taught, based on the traits it picked up.


* 
**Unsupervised Learning:** Deals with data that doesn't come with any labels. The model is left to figure out patterns or structures by itself. For example, if you expose a model to a mix of data without predefined categories, it might begin to identify natural groupings, much like children might sort their toys by size or color without anyone telling them how to do it. This enables unsupervised models to uncover hidden structures, clusters, or relationships within the data.


* 
**Deep Learning:** An advanced sub-field of ML, employs neural networks with multiple layers to enable models autonomously learn complicated patterns and representations from large datasets. The underlying workflow of deep learning relies on processing raw data to recognize both simple and intricate features. This is most effective in applications using image recognition and speech processing where complex feature hierarchies and abstract patterns are most essential. It concentrates on differentiating between classes or labels for accurate categorization to happen without necessitating a complete understanding of each class' scope.


* 
**Generative Models:** Conversely, Generative models learn to produce new data that is similar to the original set. A generative model trained on dog photos, for instance, can mix learn elements like fur textures and ear shapes to make synthetic yet realistic dog images, demonstrating the model's ability to generate new data.



B. Introduction to Generative AI and Large Language Models 

Generative AI is a branch of artificial intelligence focused on creating new content like text, images, audio, and code. It works by learning patterns from huge datasets and using that knowledge to produce new outputs that weren't directly part of its training. Unlike traditional AI, which mainly handles tasks like prediction or classification, generative AI can create outputs that feel more like human creativity and adaptability.

---

## II. 

TECHNIQUES TO IMPROVE LLM PERFORMANCE 

One of the key breakthroughs in generative AI is the development of Large Language Models (LLMs). These models, built on transformer-based architecture, are trained on vast amounts of data to understand how language works. Well-known models like GPT (Generative Pre-trained Transformer) and BERT (Bidirectional Encoder Representations from Transformers) are great examples. They're capable of understanding and generating text that feels natural, making them useful for a wide range of applications.

Because of their many different capabilities, LLMs are quite flexible when it comes to natural language processing (NLP) activities. They can comprehend references for more accurate responses, preserve contextual interactions (essential in conversational applications), and compile large papers. LLMs can also combine and comprehend various data kinds, such as text, images, and audio, thanks to their multi-modal capacities. They can also be fine-tuned to interpret different kinds of data, enhancing their relevance across various industries.

**Limitations:**

* Their computing requirements can be expensive for both deployment and training and affects accessibility.


* Issues about data privacy crop up as LLMs may find it difficult to offer context-specific responses, particularly for narrow topics that might reveal biases in their training data.


* 
**Hallucinations:** A serious problem in which models provide information that seems plausible but is either unconnected or factually inaccurate.


* 
**Context Window:** The constraint that LLMs face limits the amount of information they can process throughout extended interactions impacting coherence.


* They rely significantly on the diversity and quality of the data, as these aspects have a direct impact on their correctness and contextual relevance.



**Transfer Learning:**
Transfer learning in Large Language Models (LLMs), especially in Generative Pretrained Transformers (GPT), enables models to leverage knowledge from previous training tasks and apply it to new ones without starting from scratch. Unlike traditional machine learning, where models trained for one task, such as recognizing animals, would require complete retraining for a different task like classifying gemstones, LLMs can retain foundational knowledge and adapt to varied tasks through fine-tuning. For example, a base model like LLaMA, trained on general language understanding, can be fine-tuned to add specialized capabilities such as programming, resulting in Code LLAMA—where the model is trained further to understand coding languages. This process adds knowledge of specific languages, such as Java, if it initially only knew Python, without erasing prior learning. Such adaptability, similar to human learning, exemplifies how transfer learning enables LLMs to build and expand knowledge efficiently across different domains.

**Retrieval-Augmented Generation (RAG):**
RAG is a novel methodology that enhances LLMs by incorporating external, contextually relevant information during the generation process. RAG tackles the limitations of LLMs namely static datasets as well as lack of domain-specific expertise, by dynamically retrieving up-to-date information from external sources, ensuring more accurate and context-rich responses.

A. Naïve Method 

The Naïve method is one of the simplest approaches to AI inference. AI models undergo two key phases: the training phase and the inference phase. In the training phase, large datasets are used to train the model, embedding general knowledge that the model can use in its responses. During the inference phase, the trained model generates responses based on the input it receives.

In the Naïve method, a model responds solely based on its training data. This method is a basic example of prompt engineering, where input queries are answered directly by the model as per its original dataset, much like daily interactions with AI tools such as ChatGPT. However, this approach has limitations, especially for domain-specific inquiries, as the responses may lack accuracy if the model isn't trained on information specific to that domain. To address these limitations, RAG was developed.

B. Retrieval-Augmented Generation (RAG) 

Unlike the Naïve method, which solely relies on the original training data, RAG enhances model performance during the inference phase by integrating external domain-specific data in real-time. Before producing a response, RAG retrieves data from particular sources. It yields a more precise result. For example, RAG can obtain pertinent papers and integrate them with the model's expertise to produce an intelligent response when an inquiry entails private or internal information. This method greatly increases the model's flexibility to highly specialised areas by allowing it to respond appropriately without the need for retraining.

**Example:**
A non-RAG response to the question "Who is the current President of India?" might incorrectly answer with an outdated name, such as "Ram Nath Kovind," if this was the information available during the model's training period. Without RAG, the model relies on static data, which means it cannot reflect changes like the appointment of a new president. A RAG-enabled response, on the other hand, would retrieve current data from an outside source, enabling it to appropriately reply with the name of the current president, such as "Droupadi Murmu," if she is in office at the time of the inquiry.

The problems of static knowledge in LLMs are addressed by RAG's capacity to dynamically update and correct information through retrieval. By incorporating external, real-time data, RAG helps mitigate issues like outdated facts, hallucinations, and gaps in specialized or time-sensitive knowledge without the need for retraining, ensuring responses are accurate and current.

> 
> **Figure 1 Description (Types of RAG):** * **Naïve Method:** Training Data -> Training -> LLM -> Inference (Response). 
> 
> 
> * **RAG Method:** Training Data -> Training -> LLM. Meanwhile, External Data -> LLM -> Inference (Response). 
> 
> 
> 
> 

---

## III. 

RAG HUB ARCHITECTURE 

The RAG HUB Architecture is an innovative framework designed as a centralized repository where developers can access a curated selection of the best concepts, methods, and techniques for problem-solving in AI and technology applications. Acting as a "hub" of knowledge, RAG HUB enables developers to hand-pick solutions tailored to their specific problem statements and streamlines the problem-solving process and ensures consistency across projects.

RAG HUB empowers teams to reduce dependency on individual expertise while accelerating solution development and integration by offering an organized, continually updated database of proven strategies and cutting-edge methodologies. This approach cultivates an adaptable environment, equipping project teams with the tools to address challenges comprehensively and drive innovation in an ever-evolving technological landscape. Now, let us explore the architecture of RAG HUB in detail, focusing on the three key phases: Data Ingestion, Retrieval, and Generation.

A. Data Ingestion 

Collecting, transferring, and organizing data from various sources is what Data Ingestion is. In Retrieval-Augmented Generation (RAG) systems, this stage is essential, as it allows the model to access the vast and continually updated information it requires to produce accurate responses. A RAG model may face issues without a robustly built data ingestion pipeline due to outdated or less relevant data. Which may in turn produce inaccurate outputs with reduced effectiveness.

In the context of RAG360, the data ingestion process is structured across several essential components. Key components include:

1. 
**Data Preparation:** This stage is imperative to organize incoming data into formats to allow precise processing and retrieval. To also guarantee the production of correct and contextually relevant responses, this step entails cleaning, organising, and conditioning data before its entry into the ingestion pipeline. It requires careful data preparation for, without this step, the pipeline's data quality could deteriorate, compromising the correctness and dependability of the responses that are produced.


2. 
**Source Connectors:** Play a vital role in automating the extraction of data from various origins like databases, web APIs, and file systems, feeding these into the RAG pipeline in a proper format. This component is necessary for maintaining the data consistently ensuring that as data sources expand in number and type, the pipeline remains scalable. The primary goal of source connectors is to streamline the intake of data from diverse environments, normalizing it to be ready for further processing. As RAG systems handle increasingly varied datasets, source connectors uphold the pipeline's efficiency and structural integrity.


3. 
**Source Documents:** The ingestion pipeline encompasses files in varied formats, such as PDFs, text documents, and outputs from certain instruments. These are parsed using tools like Power Automate LayoutPDF Parser and Confluence Reader, which allow RAG systems to transform unstructured data into usable formats. This transformation is necessary to enable the system to process raw data effectively.


4. **Chunking:** Breaks down large datasets into smaller, manageable segments. It facilitates smoother processing, storage, and transfer. Higher volumes are handled without overloading the system. Different strategies can be applied:


* 
**Content-Based Chunking:** Divides data based on its meaning and structure, maintaining coherence but demanding more computational resources.


* 
**Sentence Chunking:** Separates data by complete sentences, preserving text integrity, albeit with uneven chunk sizes.


* 
**Recursive Chunking:** Creates hierarchical divisions, providing flexibility but introducing complexity in indexing.




5. **Embedding:** Transforms data into lower-dimensional vectors. It simplifies the processing and storage of essential information. In RAG360, embedding is crucial as it converts data for efficient manipulation and analysis. Embeddings can be processed **online** (e.g., OpenAI) or **offline** (e.g., Jina, Nomic), giving flexibility to RAG systems.


6. 
**Vector Searching:** Enables RAG systems to retrieve relevant data by identifying patterns in both sparse and dense vector forms.


* 
*Sparse vectors* contain limited non-zero values and represent selective items.


* 
*Dense vectors* are compact and rich in detail, capturing semantic nuances to enhance the quality of RAG output.


* This combination ensures accessibility of a broad spectrum of data granularity.




7. 
**Vector Storage:** Manages and provides access to the vectors created during data ingestion. Efficient vector storage solutions include in-memory databases like FAISS, self-hosted systems like Qdrant, and online services like Rockset. These infrastructures optimize the RAG system's response time by also maintaining accuracy.



> 
> **Figure 2 Description (System Components):** 
> The diagram illustrates the flow: Input Document -> Source Connectors -> Raw File -> Source Loaders -> Chunking -> Embedding (Offline/Online) -> Vectors (Sparse/Dense) -> Vector Data Base (Online/Self Hosted/In memory).
> *User Side:* User Query -> Query Optimization -> Embedding Model -> Searching (Semantic/Keyword/Hybrid) -> Vector Data Base -> Re-Ranking (Model based/Logical) -> Prompt + Query + Relevant Content -> Grounding -> Prompt Techniques (CoT, ToT, React) -> LLM (Online/Offline) -> Security (Guardrails) -> Output (Evaluate/Trulens). 
> 
> 

B. Retrieval 

Retrieval is needed to enhance contextual relevance and factual accuracy of generated outputs. This is generally divided into two types: Unstructured and Structured retrieval. Each plays a unique role in how data is processed, indexed, and ultimately used to supplement generative models.

**1. Unstructured Retrieval:**
Focuses on extracting information from text, documents, and web sources that don't follow a defined schema. This allows RAG models to access a large array of content existing in free-form or in unstructured formats. Key Techniques include:

* 
**Query Optimization:** Enhances interaction between queries and data sources. Includes *Query Routing* (directing inquiries) and *Query Transformation* (modifying/rephrasing queries).


* 
**Searching:** Involves finding pertinent content across extensive data sources. Techniques include:


* *Semantic Search* (meaning-based using ANN/KNN).
* *Keyword Search* (using models like BM25).
* 
*Hybrid Search* (combines both).




* 
**Meta-Data Filtering:** Narrows down results based on metadata like author or date.


* 
**Re-Ranking:** Techniques such as Model-Based Re-Ranking and Logical Ranking reorder initial results to prioritize relevance.



**2. Structured Retrieval:**
Focuses on data organized using databases or knowledge graphs. This is advantageous in precise and rapid querying and the well-defined format aids in targeted data extraction. Structured retrieval supports outputs demanding high specificity and provides context-specific information. Thus, structured retrieval adds an additional layer of precision and ensures that RAG models have access to discrete, factual data points.

C. Generation 

While generating, the large language model (LLM) uses the retrieved data to produce informed and contextually relevant responses devoid of hallucinations. The retrieved data along with the input query is processed in the generator which yields outputs reflecting both user's intent and accurate real-time information.

* 
**Grounding:** Crucial for ensuring RAG models operate with data that remains accurate and relevant over time. By incorporating real-time or domain-specific data, grounding improves the quality of generated responses.


* **Prompting Techniques:** Used to enhance the model's understanding of the input query. **Chain of Thought (CoT)** and **Tree of Thought (ToT)** are applied in complex reasoning contexts. CoT breaks down multi-step queries logically while ToT allows for a systematic exploration of all possible solutions.


* 
**Model Accessibility:** RAG models can operate offline (e.g., Ollama) or integrate online options (e.g., OpenAI, Azure OpenAI, AWS Bedrock) allowing flexibility.


* 
**Security:** RAG systems implement robust guardrails, comprising ethical, technical, and legal boundaries to govern system operations. Guardrails include Input/Output guards.


* 
**Evaluation:** Tools like **TruLens** and **Ragas Score** provide detailed metrics for assessing the particulars.



---

## IV. 

A HIGH-LEVEL DEVELOPER-FOCUSED FRAMEWORK - RAG HUB 

The sections below break down RAG HUB's core purpose, approach, and unique strengths.

A. RAG HUB—A Comprehensive Guide 

RAG HUB is a Retrieval-Augmented Generation framework designed to transform AI development into a more accessible, efficient, and goal-oriented process for developers. Unlike traditional frameworks such as LlamaIndex or LangChain, which require extensive expertise and familiarity with multiple submodules, RAG HUB provides a streamlined, question-based approach that simplifies complex workflows.

RAG HUB addresses the challenge of tool overload by offering a guided solution framework that reduces ambiguity, minimizes trial and error, and quickly directs developers to the right techniques for their projects. The framework's decision-tree logic and modular design make it easier to adjust to certain problems.

**Challenges:**
RAG HUB's modularity and adaptability bring a lot to the table but come with their own set of challenges. Complexities in retrieval can necessitate advanced expertise to unleash RAG HUB'S fullest potential. It employs decision-tree logic. Although it's powerful, it may demand more on the infrastructure end as configuration relies on sophisticated data processing and retrieval techniques.

> 
> **Figure 3 Description (Question Based Answering):** 
> This figure depicts the decision tree:
> Problem -> Intelligence? -> (No) Rule-based.
> Problem -> Intelligence? -> (Yes) AI-based -> Category? -> (GenAI/Classification/Process).
> If GenAI -> Data Complexity? -> (Complex) -> Fine-Tuning.
> If GenAI -> Data Complexity? -> (Simple) -> RAG -> (Retrieval/Indexing).
> 
> 
> 

By combining proven AI techniques such as data cleaning, embedding pipelines, and retrieval methods with a guided, question-driven structure, the framework enhances technical outcomes and supports efficient, scalable workflows.

---

V. RESULTS AND DISCUSSION 

A. Comparisons 

* 
**Traditional LLMs vs. RAG-Based Systems:** Traditional LLMs can be likened to students relying on memorized content, constrained by static, pre-trained knowledge. RAG HUB operates like an open-book approach, dynamically retrieving relevant information during inference. This reduces the need for continued retraining.



B. Limitations and Ongoing Evolution 

While RAG HUB offers transformative benefits, there are limitations. As the framework relies on continuously updated techniques, it must evolve alongside industry trends. Without regular updates, its retrieval methods may become outdated. This need for continuous evolution introduces complexity, requiring robust infrastructure.

**Impact:**
The RAG HUB framework revolutionizes AI development by introducing a question-driven approach simplifying complex tasks and accelerating the development process. It minimizes the need for in-depth technical expertise and empowers all developers to tackle advanced AI challenges.

**Flowchart Description (Fig. 3 Logic):**
For instance, if a requirement crops up to build a chatbot:

* If the application doesn't require intelligence, the architecture suggests a rule-based system.


* If it requires intelligence, based on inputs either RAG methods or fine-tuning methods will be suggested.


* It evaluates data complexity to determine whether fine-tuning or indexing is required.


* If issues arise during retrieval, solutions like decomposition, re-rank, and synthesis optimize contextual accuracy.



**Future Scope:**
The framework holds significant promise for expansion, potentially encompassing real-time feedback and extending its applicability to sectors like business intelligence.

---

## VI. 

CONCLUSION 

In conclusion, RAG HUB redefines AI development by offering a structured, question-driven framework that addresses the inherent complexities of traditional AI architectures. By guiding developers through a streamlined, decision-based process, RAG HUB simplifies solution-building, minimizing trial-and-error.

A key differentiator of RAG HUB is its question-driven approach whilst leveraging robust libraries provided by multiple frameworks such a LangChain and LlamaIndex. The framework's adaptability to different AI challenges and its potential for real-time enhancements position it as a future-ready asset. As RAG HUB continues to evolve, incorporating features like direct problem-statement input and real-time feedback, it stands as an essential, developer-centered resource.

---

REFERENCES 

* [1] Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J. and Wang, H., 2023. Retrieval-augmented generation for large language models: A survey. arXiv preprint arXiv:2312.10997. 


* [2] Barnett, S., Kurniawan, S., Thudumu, S., Brannelly, Z., Abdelrazek, M. (2024, April). Seven failure points when engineering a retrieval augmented generation system. In Proceedings of the IEEE/ACM 3rd International Conference on AI Engineering-Software Engineering for AI (pp. 194-199). 


* [3] Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.T., Rocktäschel, T. and Riedel, S., 2020. Retrieval-augmented generation for knowledge-intensive nlp tasks. Advances in Neural Information Processing Systems, 33, pp.9459-9474. 


* [4] Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.T., Rocktäschel, T. and Riedel, S., 2020. Retrieval-augmented generation for knowledge-intensive nlp tasks.  Advances in Neural Information Processing Systems, 33, pp.9459-9474.


* [5] H. Orgad, M. Toker, Z. Gekhman, R. Reichart, I. Szpektor, H. Kotek, and Y. Belinkov, "LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations," Technion, Google Research, and Apple. 


* [6] X. Wang, Z. Wang, X. Gao, F. Zhang, Y. Wu, Z. Xu, T. Shi, Z. Wang. S. Li, Q. Qian, R. Yin, C. Lv, X. Zheng, and X. Huang, "Searching for Best Practices in Retrieval-Augmented Generation," School of Computer Science, Fudan University, Shanghai, China, Shanghai Key Laboratory of Intelligent Information Processing. 


* [7] S. A. G, B. Meher Srinavas R. N. K and J. R, "CNN based Curved Path Detection and Obstacle Avoidance for Autonomous Rover," 2023 IEEE International Conference on Power Electronics, Smart Grid, and Renewable Energy (PESGRE), Trivandrum, India, 2023, pp. 1-7, doi: 10.1109/PESGRE58662.2023.10404782.  keywords: Training DC motors: Cameras;Hardware; Sensors;Convolutional neural networks; Vehicles; Convolutional Neural Network:Lane Detection: Self Driving Vehicle, 


* [8] Preference Alignment for Retrieval-Augmented Generation," Gaoling School of Artificial Intelligence, Renmin University of China: School of Artificial Intelligence, Beijing University of Posts and Telecommunications. 


* [9] Z. Jiang, X. Ma, and W. Chen, "LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs," University of Waterloo 


* [10] S. Barnett, S. Kurniawan, S. Thudumu, Z. Brannelly, and M. Abdelrazek, "Seven Failure Points When Engineering a Retrieval-Augmented Generation System," Applied Artificial Intelligence Institute, Deakin University, Geelong, Australia. 


* [11] Y. Gao, Y. Xiong. X. Gao, K. Jia, J. Pan, Y. Bi, Y. Dai, J. Sun, M. Wang, and H. Wang, "Retrieval-Augmented Generation for Large Language Models: A Survey."  Shanghai Research Institute for Intelligent Autonomous Systems, Tongji University; Shanghai Key Laboratory of Data Science, School of Computer Science, Fudan University; College of Design and Innovation, Tongji University. 


* [12] X. Ma, Y. Gong, P. He, H. Zhao, and N. Duan, "Query Rewriting for Retrieval-Augmented Large Language Models," Department of Computer Science and Engineering, Shanghai Jiao Tong University: Key Laboratory of Shanghai Education Commission for Intelligent Interaction and Cognitive Engineering, Shanghai Jiao Tong University;  Microsoft Research Asia; Microsoft Azure AI. 


* [13] X. Yang, K. Sun, H. Xin, Y. Sun, N. Bhalla, X. Chen, S. Choudhary, R. D. Gui, Z. W. Jiang, Z. Jiang, L. Kong, B. Moran, J. Wang, Y. E. Xu, A. Yan, C. Yang, E. Yuan, H. Zha, N. Tang, L. Chen, N. Scheffer, Y. Liu, N. Shah.  R. Wanga, A. Kumar, W.-t. Yih, and X. L. Dong, "CRAG Comprehensive RAG Benchmark." Meta Reality Labs, FAIR, Meta, HKUST, HKUST (GZ). 


* [14] M. Lee, S. An, and M.-S. Kim, "PlanRAG: A Plan-then-Retrieval Augmented Generation for Generative Large Language Models as Decision Makers," School of Computing, KAIST. 


* [15] J. Lee, A. Chen, Z. Dai, D. Dua, D. S. Sachan, M. Boratko, Y. Luan, S. M. R. Arnold, V. Perot, S. Dalmia, H. Hu, X. Lin, P. Pasupat, A. Amini, J. R. Cole, S. Riedel, I. Naim, M.-W.  Chang, and K. Guu, "Can Long-Context Language Models Subsume Retrieval, RAG, SQL, and More?" Google DeepMind.