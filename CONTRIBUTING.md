# Contributing

We love contributions from everyone.
By participating in this project,
you agree to abide by the torchskradon [code of conduct].

  [code of conduct]: https://github.com/tomluetjen/torchskradon/CODE_OF_CONDUCT.md

We expect everyone to follow the code of conduct
anywhere in torchskradon's project codebases,
issue trackers, chatrooms, and mailing lists.

## Contributing Code

Install the package with its development dependencies:

    pip install -e ".[dev]"

Fork the repo.

Make sure the tests pass:

    python -m pytest --benchmark-skip

Make your change, with new passing tests. Follow the existing code style;
CI enforces it with `ruff check` and `ruff format` (configured in `pyproject.toml`).

Mention how your changes affect the project to other developers and users in your
pull request description.

Push to your fork. Write a [good commit message][commit]. Submit a pull request.

  [commit]: http://tbaggery.com/2008/04/19/a-note-about-git-commit-messages.html

Others will give constructive feedback.
This is a time for discussion and improvements,
and making the necessary changes will be required before we can
merge the contribution.
