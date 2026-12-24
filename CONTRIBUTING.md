# Contributing to Sphiros

Thank you for considering contributing to Sphiros! We welcome contributions from everyone. Please follow the guidelines below to ensure a smooth contribution process.

## How to Contribute

1. **Fork the Repository**  
   Create a fork of this repository to your GitHub account.

2. **Clone the Repository**  
   Clone your forked repository to your local machine:
   ```bash
   git clone https://github.com/your-username/sphiros.git
   ```

3. **Create a Branch**  
   Create a new branch for your feature or bug fix:
   ```bash
   git checkout -b feature-or-bugfix-name
   ```

4. **Make Changes**  
   Make your changes in the codebase. Ensure your changes adhere to the project's coding standards,
   in particular the [device-code standards](docs/standards/device-code.md) for anything that runs in a Kokkos kernel.

5. **Test Your Changes**  
   Run the tests to ensure your changes do not break existing functionality.
   GPU suites do not run on a plain pull request: run `ci/run-gpu-tests.sh` on a machine with an
   NVIDIA GPU, or ask a maintainer to add the `run-gpu` label.

6. **Commit Your Changes**  
   Write clear and concise commit messages:
   ```bash
   git commit -m "Description of the changes"
   ```

7. **Push Your Changes**  
   Push your branch to your forked repository:
   ```bash
   git push origin feature-or-bugfix-name
   ```

8. **Create a Pull Request**  
   Open a pull request from your branch to the `main` branch of this repository. Provide a detailed description of your changes.

## Reporting Issues

If you encounter any issues, please open an issue in the repository with a detailed description of the problem.

## License

By contributing to this project, you agree that your contributions will be licensed under the [MIT License](LICENSE).

Thank you for your contributions!
