"""Command-line interface for event creation, training, and testing."""

import click

from . import __version__
from .config import CreateEventsConfig, TestConfig, TrainConfig, load_yaml
#from .workflow import EventCreationWorkflow, TestingWorkflow, TrainingWorkflow


@click.group()
@click.version_option(__version__, prog_name="station-nowcast")
def main():
    """Create event datasets, train nowcasting models, and evaluate them."""


@main.command("create-events")
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
def create_events(config):
    from .workflow import EventCreationWorkflow

    """Create event-based station inputs from a standard-format CSV."""
    result = EventCreationWorkflow(
        load_yaml(config, CreateEventsConfig)
    ).run()
    click.echo(f"Event datasets saved to: {result}")


@main.command("train")
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
def train(config):
    from .workflow import TrainingWorkflow

    """Train and internally evaluate an MLP nowcasting model."""
    model_path, metrics = TrainingWorkflow(
        load_yaml(config, TrainConfig)
    ).run()

    click.echo(f"Model saved to: {model_path}")
    if not metrics:
        click.echo("Internal testing disabled (test: 0). Use the test command for a separate period.")
        return
    click.echo("Holdout metrics:")
    for name, value in metrics.items():
        if name != "ConfusionMatrix":
            click.echo(f"- {name}: {value:.3f}")


@main.command("test")
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
def test(config):
    from .workflow import TestingWorkflow

    """Evaluate a saved model against separate test event datasets."""
    metrics = TestingWorkflow(load_yaml(config, TestConfig)).run()

    click.echo("Test metrics:")
    for name, value in metrics.items():
        if name != "ConfusionMatrix":
            click.echo(f"- {name}: {value:.3f}")


if __name__ == "__main__":
    main()
