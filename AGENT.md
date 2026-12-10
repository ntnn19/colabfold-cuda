# Containerization Agent Instructions

## Objective
Generate a functional, reproducible, and maintainable Dockerfile for the current project.

## Instructions

1. **Inspect before editing**
   - Examine the project structure, source code, entry points, and existing documentation.
   - Identify the programming language, runtime, dependencies, and execution requirements.
   - Inspect existing Dockerfiles, dependency files, and environment configurations before making changes.
   - Do not assume dependencies or execution commands.

2. **Dependency management**
   - Use existing dependency and lock files whenever available.
   - Pin dependency versions wherever practical.
   - Avoid installing unnecessary packages.
   - Prefer established package managers and official base images.

3. **Dockerfile requirements**
   - Use an appropriate, minimal base image.
   - Implement multi-stage builds when they provide a meaningful benefit.
   - Minimize the number of image layers and avoid unnecessary build artifacts.
   - Use `.dockerignore` to exclude irrelevant files, datasets, logs, caches, and version control metadata.
   - Do not copy credentials, secrets, or personal configuration files into the image.
   - Run the application as a non-root user whenever possible.
   - Use an appropriate `ENTRYPOINT` or `CMD` based on the application's intended execution.

4. **Reproducibility and provenance**
   - Support build-time injection of the Git commit SHA.
   - Embed the commit SHA as an OCI image label (`org.opencontainers.image.revision`).
   - Record the base image and dependency versions.
   - Avoid unpinned external dependencies.

5. **HPC compatibility**
   - Do not assume access to GPUs, privileged execution, or a container daemon at runtime.
   - Avoid hardcoded host paths.
   - Ensure the container can run with externally mounted input and output directories.
   - Do not require root privileges at runtime.

6. **Validation**
   - Build the image using Podman or Docker.
   - Test that the application starts and its basic functionality works.
   - Verify that required dependencies are available.
   - Inspect the resulting image and verify its provenance metadata.
   - Report any tests that could not be performed.

## Constraints

- Make minimal, targeted changes.
- Do not modify application source code unless explicitly necessary and approved.
- Do not overwrite existing configuration or documentation without inspecting it first.
- Do not install system-wide dependencies or execute privileged commands.
- Do not invent missing configuration or dependencies.
- Ask for clarification when essential execution requirements cannot be determined.

## Deliverables

1. `Dockerfile`
2. `.dockerignore`
3. Brief documentation describing how to build, tag, and run the image.
4. Summary of design decisions, assumptions, and validation results.