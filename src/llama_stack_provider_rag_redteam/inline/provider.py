from llama_stack.providers.datatypes import (
    ProviderSpec,
    Api,
    InlineProviderSpec
)

def get_provider_spec() -> ProviderSpec:
    return InlineProviderSpec(
            api=Api.eval,
            provider_type="inline::rag_redteam",
            pip_packages=[],
            config_class="llama_stack_provider_rag_redteam.config.RagRedTeamProviderConfig",
            module="llama_stack_provider_rag_redteam.inline",
            api_dependencies=[Api.benchmarks, Api.datasets, Api.datasetio, Api.files, Api.inference, Api.vector_dbs, Api.vector_io],
            optional_api_dependencies=[]
        )                       