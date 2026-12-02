## Project Work: RAG SYSTEM IMPLEMENTATION FOR DOCUMENT PROCESSING

## Course No: AIMLCZG628T Course Title: Project Work Project Work Done by: Student Name: Aman Babbar BITS ID: 2024AC05737 Degree Program: M.Tech in Artificial Intelligence&amp; Machine Learning Research Area: GenAI and LLM Project Work carried out at: Deloitte Consulting India Private Limited, Bengaluru

<!-- image -->

## BIRLA INSTITUTE OF TECHNOLOGY &amp; SCIENCE , PILANI VIDYA VIHAR , PILANI , RAJASTHAN - 333031.

## October , 2026

## Contents

|   1.  | Broad Area of Work                         |   3 |
|-------|--------------------------------------------|-----|
|    2. | Background                                 |   3 |
|    3. | Objectives                                 |   3 |
|    4. | Scope of Work                              |   4 |
|    5. | Plan of Work                               |   4 |
|    6. | Literature References                      |   5 |
|    7. | Particulars of the Supervisor and Examiner |   6 |
|    8. | Remarks of the Supervisor                  |   6 |

## 1 . Broad Area of Work

This dissertation lies at the intersection of Natural Language Processing (NLP), Information Retrieval, and Generative AI. The project explores the development of an intelligent document processing system that utilizes a Retrieval-Augmented Generation (RAG) architecture to accurately query and extract insights from unstructured PDF documents. The proposed system also incorporates privacy-preserving mechanisms through automated detection and redaction of Personally Identifiable Information (PII) in document content and retrieved contexts before passing information to the generative language model, ensuring that enterprise document processing is both highly accurate and privacy-compliant.

## 2 . Background

Enterprises and organizations frequently struggle to extract precise information from massive volumes of unstructured documents, such as PDFs, technical manuals, and operational reports. Current methods present several challenges:

- Traditional keyword-based search lacks semantic understanding, leading to poor retrieval accuracy and high manual search times.
- Standalone Large Language Models (LLMs) are prone to "hallucinations" when queried on proprietary or domain-specific data not present in their training set.
- Processing internal documents often exposes sensitive personal data (PII), creating critical privacy and compliance risks.

Recent advancements in dense vector embeddings, vector databases, and RAG frameworks enable the creation of systems that ground LLM responses in factual, retrieved context. This project leverages these advances to build a secure, highly accurate generative Q&amp;A pipeline that understands semantic intent while automatically mitigating data privacy risks through token-classification redaction..

## 3. Objectives

The objectives of my project are as follows:

- To design and develop an end-to-end Retrieval-Augmented Generation (RAG) pipeline for semantic search and automated question-answering over PDF

documents.

- To extract, chunk, and convert document text into dense semantic embeddings using Sentence Transformers.
- To implement a high-performance similarity search and retrieval mechanism utilizing FAISS vector indexing.
- To implement guardrails for the automated detection and redaction of PII within retrieved document contexts.
- To synthesize context-aware, accurate responses using generative LLMs based solely on the securely retrieved data.
- To deploy the integrated RAG and redaction pipeline as a scalable, real-time FastAPI microservice.

## 4 . Scope of Work

The scope of work involves independently designing, developing, and evaluating the end-to-end pipeline covering the following modules:

- Data Ingestion &amp; Preprocessing: Automatically parse unstructured PDF documents, then chunk and clean text using Python to prepare the data for embedding generation.
- Vectorization &amp; Indexing: Generating semantic embeddings for document chunks using Sentence Transformers and constructing a highly efficient FAISS index for rapid semantic similarity search.
- Context Retrieval: Developing a retrieval engine that maps user queries to the most semantically relevant document chunks within the vector database.
- PII Redaction Module: Implementing Guardrails to identify and stop sensitive entities (e.g., names, IDs, contacts) in the retrieved context before generation.
- Generative Q&amp;A: Integrate an LLM to formulate precise, natural-language answers strictly constrained to the retrieved and redacted context.
- Deployment: Packaging the integrated RAG and PII redaction pipeline as a modular RESTful service using FastAPI, enabling integration with external applications and

user interfaces.

## 5. Plan of Work

| Phases                                                             | Start Date-End Date    | Work to be done                                                                                                                                                                                                 |
|--------------------------------------------------------------------|------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Literature Review & Problem Definition                             | 10 Nov – 20 Nov 2026   | Study existing RAG architectures, document processing techniques, semantic search, embedding models, and LLMs; define problem statement, system architecture, and technology stack.                             |
| Data Collection & Document Preprocessing                           | 21 Nov – 5 Dec 2026    | Collect sample PDF, DOCX, and TXT documents; implement document upload, text extraction, cleaning, normalization, and preprocessing                                                                             |
| Document Chunking & Embedding Generation                           | 6 Dec – 15 Dec 2026    | pipeline. Implement text chunking with configurable chunk sizes and overlap, embedding models, and generate vector representations.                                                                             |
| Vector Database & Semantic Retrieval                               | 16 Dec – 31 Dec 2026   | Integrate FAISS/ChromaDB for vector storage and indexing, implement semantic similarity search, query embedding, and Top-K relevant document retrieval.                                                         |
| RAG Integration, Guardrail Implementation & Performance Evaluation | 1 Jan – 15 Jan 2027    | Integrate the retrieval pipeline with an LLM; implement context-aware question answering and source attribution; evaluate retrieval accuracy, answer relevance, Guardrails, faithfulness, and response latency. |
| Deployment & Documentation                                         | 16 Jan – 28 Jan 2027   | Develop the application pipeline to convert it into microservices using FastAPI, and finalize the report and project documentation.                                                                             |

## 6. Literature References

The state of the art is the base for any successful research project. In the current project, the literature on the new domain of conversational information retrieval is considered. The following are the journals from the preliminary literature review.

- [1] Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- [2] Reimers &amp; Gurevych (2019), Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks
- [3] Karpukhin et al. (2020), Dense Passage Retrieval for Open-Domain Question Answering
- [4] Johnson, Douze &amp; Jégou (2017), Billion-scale similarity search with GPUs
- [5] Izacard &amp; Grave (2021), Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering

## 7 . Particulars of the Supervisor and Examiner

|                                     | Supervisor                                          | Additional Examiner                                |
|-------------------------------------|-----------------------------------------------------|----------------------------------------------------|
| Name                                | Ashu Jain                                           | Ditesh, Balakrishna Poojari                        |
| Qualification                       | B.Tech in Electronics and Communication Engineering | B.E. - Computer                                    |
| Designation                         | Manager, Lead AI and Data Science Engineer II       | Senior Consultant                                  |
| Employing Organization and Location | Deloitte Consulting India Private Limited, Pune     | Deloitte Consulting India Private  Limited, Mumbai |
| Phone No.(with  STD Code)           | 9004440422                                          | 7507839514                                         |
| Email Address                       | Ashujain2@deloitte.com                              | dbalakrishnapooja@deloitte.com                     |

## 8. Remarks of the Supervisor

This Project work addresses a critical industry challenge: enabling secure, accurate, and rapid information retrieval from proprietary unstructured data. By combining robust RAG architectures (FAISS, Sentence Transformers) with automated PII redaction models, the proposed system effectively solves the dual problems of LLM hallucination and data privacy. The project demonstrates strong technical depth in NLP, vector search systems, and LLMs. It is expected to deliver a scalable, highly practical solution with measurable improvements in document querying efficiency and compliance management.

## Information about the Supervisor:

Name: Ashu Jain

Designation: Manager, Lead AI and Data Science Engineer II

## BIRLA INSTITUTE OF TECHNOLOGY &amp; SCIENCE , PILANI WORK INTEGRATED LEARNING PROGRAMMES (WILP) DIVISION FIRST SEMESTER OF ACADEMIC YEAR 2026-2027

## AIMLCZG628T: PROJECT WORK OUTLINE

| STUDENT ID No.                                               | 2024AC05737                                                                                     |
|--------------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| NAME OF THE STUDENT                                          | Aman Babbar                                                                                     |
| 2024AC05737@wilp.bits-pilani.ac.in                           | STUDENT'S EMAIL ADDRESS                                                                         |
| Deloitte Consulting India Private Limited,  Bengaluru        | STUDENT'S EMPLOYING ORGANIZATION & LOCATION                                                     |
| SUPERVISOR'S NAME                                            | Ashu Jain                                                                                       |
|                                                              | SUPERVISOR'S EMPLOYING ORGANIZATION & LOCATION  Deloitte Consulting India Private Limited, Pune |
| Ashujain2@deloitte.com                                       | SUPERVISOR'S EMAIL ADDRESS                                                                      |
| Ditesh, Balakrishna Poojari ADDITIONAL EXAMINER'S EMPLOYING  | ADDITIONAL EXAMINER'S NAME                                                                      |
| ORGANIZATION & LOCATION  ADDITIONAL EXAMINER'S EMAIL ADDRESS | Deloitte Consulting India Private Limited, Mumbai dbalakrishnapooja@deloitte.com                |
| DISSERTATION / PROJECT / PROJECT WORK TITLE                  | RAG System Implementation for Document Processing                                               |

Please prepare the outline as a separate document with the following sections, along with the above identification information.

1. Cover Page with Student ID No., Name, Course Number, Course Title and Dissertation / Project / Project Work Title, Broad Academic Area of Work.
2. Background (Relevance of the Project to the current work environment in the employing organization)
3. Objectives
4. Scope of Work (To be done by the student independently)
5. Plan of Work (Work to be done during the semester)
6. Literature References
7. Particulars of the Supervisor and Additional Examiner
8. Remarks of the Supervisor

<!-- image -->

<!-- image -->

<!-- image -->

| Signature of Student    | Signature of Supervisor    | Signature of Additional Examiner    |
|-------------------------|----------------------------|-------------------------------------|
| Name: Aman Babbar       | Name: Ashu Jain            | Name: Ditesh ,  Balakrishna Poojari |