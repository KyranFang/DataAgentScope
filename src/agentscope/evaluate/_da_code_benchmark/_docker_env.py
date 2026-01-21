# -*- coding: utf-8 -*-
"""Docker environment for DA-Code benchmark execution."""
import os
import time
import hashlib
import shutil
import logging
from pathlib import Path
from typing import Optional

import docker
from docker.models.containers import Container
from docker.client import DockerClient
from docker.errors import ImageNotFound


logger = logging.getLogger(__name__)

START_UP_DELAY = 2
DEFAULT_TIMEOUT = 60
DEFAULT_WORK_DIR = "/workspace"


class DockerEnvironment:
    """Docker environment for isolated code execution in DA-Code benchmark."""

    def __init__(
        self,
        container_name: str,
        image_name: str = "da_code_image",
        work_dir: str = DEFAULT_WORK_DIR,
        mnt_dir: str | None = None,
        source_files: dict[str, str] | None = None,
    ) -> None:
        """Initialize Docker environment.

        Args:
            container_name (`str`):
                Name for the Docker container.
            image_name (`str`):
                Docker image name to use.
            work_dir (`str`):
                Working directory inside the container.
            mnt_dir (`str | None`):
                Host directory to mount to container workspace.
            source_files (`dict[str, str] | None`):
                Source files to copy into the container workspace.
        """
        self.container_name = container_name
        self.image_name = image_name
        self.work_dir = work_dir
        self.mnt_dir = mnt_dir or f"/tmp/da_code_{container_name}"
        self.source_files = source_files or {}
        
        self.container: Optional[Container] = None
        self.client: Optional[DockerClient] = None
        self.init_files_hash: dict[str, str] = {}
        
        self._setup_environment()

    def _setup_environment(self) -> None:
        """Setup Docker environment and container."""
        os.makedirs(self.mnt_dir, exist_ok=True)
        self._clean_directory(self.mnt_dir)
        
        self._copy_source_files()
        
        self._construct_container()
        
        self.init_files_hash = self._get_files_hash()
        logger.info(f"Docker environment setup complete for {self.container_name}")

    def _copy_source_files(self) -> None:
        """Copy source files to mount directory."""
        for filename, filepath in self.source_files.items():
            dest_path = os.path.join(self.mnt_dir, filename)
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            shutil.copy(filepath, dest_path)
            logger.debug(f"Copied {filename} to {dest_path}")

    def _construct_container(self) -> None:
        """Construct and start Docker container."""
        self.client = docker.from_env()
        
        try:
            existing_container = self.client.containers.get(self.container_name)
            existing_container.stop()
            existing_container.remove()
            logger.info(f"Removed existing container {self.container_name}")
        except docker.errors.NotFound:
            pass
        except docker.errors.APIError:
            pass
        
        src_dir = str(Path(self.mnt_dir).absolute())
        volumes = {src_dir: {"bind": self.work_dir, "mode": "rw"}}
        
        try:
            image = self.client.images.get(self.image_name)
        except ImageNotFound:
            image = self._build_or_pull_image()
        
        self.container = self.client.containers.run(
            image=image,
            volumes=volumes,
            detach=True,
            tty=True,
            stdout=True,
            stderr=True,
            stdin_open=True,
            name=self.container_name,
        )
        
        time.sleep(START_UP_DELAY)
        logger.info(
            f"Container started: name={self.container.name}, "
            f"id={self.container.id[:12]}"
        )

    def _build_or_pull_image(self) -> docker.models.images.Image:
        """Build or pull Docker image if not found locally."""
        dockerfile_dir = os.path.join(
            os.path.dirname(__file__),
            "da-code",
            "da_agent",
            "images",
            self.image_name,
        )
        
        if os.path.exists(dockerfile_dir):
            logger.info(
                f"Building image {self.image_name} from {dockerfile_dir}"
            )
            image, build_logs = self.client.images.build(
                path=dockerfile_dir,
                tag=self.image_name,
                rm=True,
            )
            for log in build_logs:
                if "stream" in log:
                    logger.debug(log["stream"].strip())
            return image
        else:
            logger.info(f"Pulling image {self.image_name} from Docker Hub")
            return self.client.images.pull(self.image_name)

    def execute_code(
        self,
        code: str,
        language: str = "python",
        timeout: int = DEFAULT_TIMEOUT,
    ) -> tuple[int, str]:
        """Execute code in the Docker container with timeout.

        Args:
            code (`str`):
                Code to execute.
            language (`str`):
                Programming language (python, bash, sql).
            timeout (`int`):
                Execution timeout in seconds.

        Returns:
            `tuple[int, str]`:
                Exit code and output/error message.
        """
        if not self.container:
            raise RuntimeError("Container not initialized")
        
        if language == "python":
            cmd = ["python", "-c", code]
        elif language == "bash":
            cmd = ["bash", "-c", code]
        else:
            raise ValueError(f"Unsupported language: {language}")
        
        try:
            import signal
            
            def timeout_handler(signum, frame):
                raise TimeoutError(f"Code execution timeout after {timeout}s")
            
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
            
            try:
                exit_code, output = self.container.exec_run(
                    cmd,
                    workdir=self.work_dir,
                    demux=True,
                )
                
                stdout_output = output[0].decode("utf-8") if output[0] else ""
                stderr_output = output[1].decode("utf-8") if output[1] else ""
                
                combined_output = stdout_output
                if stderr_output:
                    combined_output += f"\n{stderr_output}"
                
                return exit_code, combined_output.strip()
            
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
        
        except TimeoutError as e:
            logger.error(f"Code execution timeout: {e}")
            return -1, f"TIMEOUT: {str(e)}"
        
        except Exception as e:
            logger.error(f"Error executing code: {e}")
            return -1, f"ERROR: {str(e)}"

    def _get_files_hash(self) -> dict[str, str]:
        """Get hash of all files in mount directory."""
        files_hash = {}
        for root, _, files in os.walk(self.mnt_dir):
            for filename in files:
                filepath = os.path.join(root, filename)
                files_hash[filepath] = self._calculate_sha256(filepath)
        return files_hash

    @staticmethod
    def _calculate_sha256(filepath: str) -> str:
        """Calculate SHA256 hash of a file."""
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    @staticmethod
    def _clean_directory(directory: str) -> None:
        """Clean all files in a directory using robust removal."""
        if not os.path.exists(directory):
            return
        for item in os.listdir(directory):
            item_path = os.path.join(directory, item)
            DockerEnvironment.force_remove_path(item_path)

    @staticmethod
    def force_remove_path(path: str) -> None:
        """
        Forcibly remove a file or directory using a Docker container to handle
        permission issues.
        """
        if not os.path.exists(path):
            logger.debug(f"Path not found, skipping removal: {path}")
            return

        client = None
        try:
            client = docker.from_env()
            p = Path(path).absolute()
            parent_dir = str(p.parent)
            item_to_remove = p.name

            logger.info(f"Forcibly removing path: {p}")

            # Mount the parent directory and remove the specific item from within it
            client.containers.run(
                image="alpine",
                command=["sh", "-c", f"rm -rf /data/{item_to_remove}"],
                volumes={parent_dir: {"bind": "/data", "mode": "rw"}},
                remove=True,
            )
            logger.info(f"Successfully removed path: {p}")
        except Exception as e:
            logger.error(f"Failed to forcibly remove {path}: {e}")
            # Fallback for safety, though it might also fail
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.unlink(path)
            except Exception as fallback_error:
                logger.error(
                    f"Fallback removal for {path} also failed: {fallback_error}",
                )
        finally:
            if client:
                client.close()

    def get_changed_files(self) -> dict[str, list[str]]:
        """Get files that were added or changed since initialization.

        Returns:
            `dict[str, list[str]]`:
                Dictionary with 'added_files' and 'changed_files' lists.
        """
        current_hash = self._get_files_hash()
        added_files = []
        changed_files = []
        
        for filepath, file_hash in current_hash.items():
            if filepath not in self.init_files_hash:
                added_files.append(filepath)
            elif self.init_files_hash[filepath] != file_hash:
                changed_files.append(filepath)
        
        return {
            "added_files": added_files,
            "changed_files": changed_files,
        }

    def close(self) -> None:
        """Stop and remove the Docker container."""
        if self.container:
            try:
                self.container.stop()
                self.container.remove()
                logger.info(f"Container {self.container_name} stopped and removed")
            except Exception as e:
                logger.error(f"Error stopping container: {e}")
        
        if self.client:
            self.client.close()

    def __enter__(self) -> "DockerEnvironment":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()