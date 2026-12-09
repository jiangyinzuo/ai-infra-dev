"""Repository code and resources; DEVTOOLS_DATA_DIR overrides this host only."""

from ssh_common.config import ARM64_TOOL_PLATFORM, devtools_data_root

DATA_ROOT = devtools_data_root()
PLATFORM_DIR = DATA_ROOT / ARM64_TOOL_PLATFORM
