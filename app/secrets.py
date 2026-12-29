# Copyright 2026 TrailPeak Outfitters (Synthetic Demo)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Secure secret loading backed by Google Cloud Secret Manager.

Reads credentials from Secret Manager via ``access_secret_version`` when running
in Google Cloud, with an environment-variable fallback for local development and
automated unit tests. Secret values are never logged.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

logger = logging.getLogger(__name__)


class SecretManagerProvider:
    """Retrieves secrets from Google Cloud Secret Manager or environment variables."""

    def __init__(self, project_id: str | None = None) -> None:
        self._project_id = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT")
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google.cloud import secretmanager

            self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def get_secret(
        self,
        secret_id: str,
        *,
        env_var: str | None = None,
        version: str = "latest",
        default: str | None = None,
    ) -> str | None:
        """Resolves a secret value without logging sensitive material.

        Resolution order:
        1. Explicit environment variable (for Cloud Run ``--set-secrets`` mounts
           or local ``.env`` development).
        2. Google Cloud Secret Manager ``access_secret_version`` when
           ``GOOGLE_CLOUD_PROJECT`` is configured and ``USE_SECRET_MANAGER`` is
           enabled.
        3. Provided ``default`` value.

        Args:
            secret_id: The Secret Manager secret identifier.
            env_var: Optional environment variable name checked first.
            version: Secret Manager version alias or number.
            default: Fallback value when no secret is configured.

        Returns:
            The resolved secret string, or ``default`` if unavailable.
        """
        if env_var:
            env_value = os.environ.get(env_var)
            if env_value:
                return env_value

        use_sm = os.environ.get("USE_SECRET_MANAGER", "false").lower() in {
            "1",
            "true",
            "yes",
        }
        if use_sm and self._project_id:
            resource_name = (
                f"projects/{self._project_id}/secrets/{secret_id}/versions/{version}"
            )
            try:
                client = self._get_client()
                response = client.access_secret_version(request={"name": resource_name})
                return response.payload.data.decode("utf-8")
            except Exception as exc:
                logger.warning(
                    "Secret Manager lookup failed; falling back to default",
                    extra={
                        "event": "secret_lookup_fallback",
                        "secret_id": secret_id,
                        "error_type": type(exc).__name__,
                    },
                )

        return default


@lru_cache(maxsize=1)
def get_secret_provider() -> SecretManagerProvider:
    """Returns the process-wide SecretManagerProvider singleton."""
    return SecretManagerProvider()
