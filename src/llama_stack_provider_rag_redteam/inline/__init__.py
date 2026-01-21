import logging
from typing import Dict, Optional

from llama_stack.apis.datatypes import Api
from llama_stack.providers.datatypes import ProviderSpec

from ..config import RagRedTeamProviderConfig
from .rag_redteam import RagRedTeamAdapter

# Set up logging
logger = logging.getLogger(__name__)

async def get_provider_impl(
        config: RagRedTeamProviderConfig,
        deps: Optional[Dict[Api, ProviderSpec]] = None,
) -> RagRedTeamAdapter:
    """Get an inline RagRedTeam implementation from the configuration.

    Args:
        config: RagRedTeam configuration
        deps: Optional dependencies

    Returns:
        Configured RagRedTeam implementation

    Raises:
        Exception: If configuration is invalid
    """
    try:
        if deps is None:
            deps = {}

        # Extract base_url from config if available
        base_url = None
        if hasattr(config, "base_url"):
            base_url = config.base_url
            logger.debug(f"Using base_url from config: {base_url}")

        impl = RagRedTeamAdapter(config=config, deps=deps)
        await impl.initialize()
        return impl
    except Exception as e:
        raise Exception(
            f"Failed to create inline RagRedTeam implementation: {str(e)}"
        ) from e

__all__ = [
     # Factory methods
    "get_provider_impl",
    # Configurations
    "RagRedTeamAdapter",
]