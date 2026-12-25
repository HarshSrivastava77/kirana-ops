from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from langfuse import Langfuse, propagate_attributes

from kirana.config import Settings


class RequestTracer:
    def __init__(self, settings: Settings) -> None:
        public = settings.langfuse_public_key.get_secret_value()
        secret = settings.langfuse_secret_key.get_secret_value()
        self._client = (
            Langfuse(
                public_key=public,
                secret_key=secret,
                base_url=settings.langfuse_host or None,
            )
            if public and secret
            else None
        )

    @contextmanager
    def trace(self, request_id: str, thread_id: str | None) -> Iterator[None]:
        stack = ExitStack()
        try:
            if self._client is not None:
                stack.enter_context(
                    propagate_attributes(session_id=thread_id, metadata={"request_id": request_id})
                )
                stack.enter_context(
                    self._client.start_as_current_observation(
                        name="http.request", as_type="span", input=None, output=None
                    )
                )
        except Exception:
            stack.close()
            stack = ExitStack()
        try:
            yield
        finally:
            # Exception messages can contain request data; never pass them to the exporter.
            stack.close()

    def close(self) -> None:
        if self._client is not None:
            self._client.flush()
