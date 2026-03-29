from app.core.config import Settings
from app.services.parakeet_provider import ParakeetTDTProvider
from app.services.providers import ASRProvider


def build_provider_registry(settings: Settings) -> dict[str, ASRProvider]:
    providers: list[ASRProvider] = [
        ParakeetTDTProvider(settings=settings),
    ]
    return {provider.name: provider for provider in providers}
