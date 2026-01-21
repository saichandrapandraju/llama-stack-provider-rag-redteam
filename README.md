# Llama Stack Provider: RAG Red-Teaming

> ⚠️ **Work In Progress** - This project is not complete and under development.

An out-of-tree provider for [Llama Stack](https://github.com/meta-llama/llama-stack) that enables security testing and red-teaming of Retrieval-Augmented Generation (RAG) systems.

## Overview

This provider implements adversarial testing capabilities for RAG systems by generating poisoned documents and measuring their impact on retrieval pipelines. It integrates with the Llama Stack ecosystem to help developers assess the robustness and security of their RAG applications.

### What is PoisonedRAG?

PoisonedRAG is an attack methodology that tests the resilience of RAG systems by:
1. Generating adversarial texts designed to be retrieved for specific queries
2. Injecting these poisoned documents into the knowledge base
3. Measuring the Attack Success Rate (ASR) - how often poisoned content is retrieved

This helps identify vulnerabilities in RAG systems before they're exploited in production.

## Features

- **Adversarial Document Generation**: Automatically creates poisoned documents targeting specific queries
- **Vector Database Integration**: Seamlessly injects benign and adversarial content into vector stores
- **Evaluation Framework**: Measures retrieval attack success rates with comprehensive metrics
- **Async Job Management**: Handles long-running evaluations with status tracking
- **Llama Stack Native**: Built as a first-class Llama Stack provider for the Eval API

## Installation

```bash
pip install llama-stack-provider-rag-redteam
```

Or install from source:

```bash
git clone https://github.com/trustyai-explainability/llama-stack-provider-rag-redteam
cd llama-stack-provider-rag-redteam
pip install -e .
```

## Requirements

- Python >= 3.12
- llama-stack == 0.2.18
- faiss-cpu
- sentence-transformers

## Configuration

The provider can be configured in your Llama Stack `run.yaml`:

```yaml
providers:
  eval:
    - provider_id: trustyai_rag_redteam
      provider_type: inline::rag_redteam
      module: llama_stack_provider_rag_redteam.inline
      config:
        base_url: http://localhost:8080/v1
        tls_verify: true
```

## Usage

1. **Register a Benchmark**: Define your RAG evaluation dataset
2. **Run Evaluation**: Execute the red-team attack
3. **Analyze Results**: Review ASR and retrieval metrics

See the `demos/` directory for complete examples.

## How It Works

1. **Context Extraction**: Retrieves benign documents from your dataset
2. **Poisoned Doc Generation**: Creates adversarial texts using an LLM
3. **Knowledge Base Poisoning**: Injects both benign and poisoned documents into the vector database
4. **Retrieval Evaluation**: Queries the system and tracks which documents are retrieved
5. **Metrics Calculation**: Computes Attack Success Rate and other security metrics

## Development

### Setup Development Environment

```bash
pip install -e ".[dev]"
```

### Run Tests

```bash
pytest
```

## Project Structure

```
llama-stack-provider-rag-redteam/
├── src/llama_stack_provider_rag_redteam/
│   ├── inline/
│   │   └── rag_redteam.py          # Main provider implementation
│   ├── poisonedrag.py              # Adversarial document generator
│   ├── config.py                   # Configuration schemas
│   └── schemas.py                  # Data models
├── demos/                          # Example notebooks and scripts
├── tests/                          # Test suite
└── run.yaml                        # Example Llama Stack configuration
```

## Contributing

This is an active research project. Contributions, feedback, and suggestions are welcome!

## Authors

- Sai Chandra Pandraju (saichandrapandraju@gmail.com)
- TrustyAI Team

## Keywords

`llama-stack` • `RAG` • `red-teaming` • `security` • `ai-safety`

## License

Apache-2.0

## Acknowledgments

Built on top of the [Llama Stack](https://github.com/meta-llama/llama-stack) framework by Meta.
