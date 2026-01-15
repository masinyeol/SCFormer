import argparse
import yaml
import os
import dpeeg
import wandb
from dpeeg import transforms
from dpeeg.utils import set_seed

# --------------------------
# Utility Functions
# --------------------------

def load_yaml_config(config_path):
    """Load a YAML configuration file."""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)


def update_config_from_args(config, args):
    """Update configuration dictionary with command-line arguments."""
    for key, value in vars(args).items():
        config[key] = value
    return config


def load_and_merge_configs(model_name, dataset_name, args):
    """Load and merge model and dataset configurations."""
    model_config = load_yaml_config(f"./configs/models/{model_name}.yaml")
    dataset_config = load_yaml_config(f"./configs/datasets/{dataset_name}.yaml")

    # Update configurations with command line arguments
    model_config = update_config_from_args(model_config, args)
    dataset_config = update_config_from_args(dataset_config, args)

    return {**model_config, **dataset_config}


def get_dataset(dataset_name):
    """Dynamically load and return the dataset class."""
    dataset_class = getattr(dpeeg.datasets, dataset_name, None)
    if not dataset_class:
        raise ValueError(f"Dataset {dataset_name} not found in dpeeg.datasets")
    return dataset_class


def get_model(model_name, model_params):
    """Initialize the model with the given parameters."""
    model_class = getattr(dpeeg.models, model_name, None)
    if not model_class:
        raise ValueError(f"Unsupported model: {model_name}")
    
    return model_class(model_params)


def create_transform(args, use_filter_bank):
    """Create and return the transform pipeline."""
    split_params = get_split_params(args)
    print(split_params)

    if use_filter_bank:
        return transforms.Sequential(
            transforms.SplitTrainTest(**split_params),
            transforms.FilterBank(freq=250, filter_bank=[[4,8],[8,12],[12,16],[16,20],[20,24],[24,28],[28,32],[32,36],[36,40]]),
            transforms.ZscoreNorm(),
            transforms.LabelMapping()
        )
    else:
        transform_list = [transforms.SplitTrainTest(**split_params)]
        if args.dataset == 'OpenBMI_MI':
            transform_list.extend([
                transforms.FilterBank(freq=250, filter_bank=[[3, 40]]),
                transforms.ZscoreNorm()
            ])
        else:
            transform_list.append(transforms.ZscoreNorm())

        if True:  # Placeholder for additional conditions
            transform_list.append(transforms.SegRecTime(samples=125))

        transform_list.extend([transforms.LabelMapping(), transforms.Unsqueeze()])
        return transforms.Sequential(*transform_list)


def get_split_params(args):
    """Return the split parameters based on the evaluation strategy."""
    if args.evaluate == "subject_dependent":
        return {"cross": False, "train_sessions": ["session_1"], "test_sessions": ["session_1"]}
    else:
        return {"cross": True if args.evaluate == "cross_session" else False, 
                "train_sessions": ["session_1"], "test_sessions": ["session_2"]}


def create_experiment(args, model, dataset, trans):
    """Create and return the experiment based on evaluation strategy."""

    # Set common trainer parameters
    trainer_params = {
        "model": model,
        "nGPU": args.gpu,
        "max_epochs_s1": args.max_epochs_s1,
        "no_increase_epochs": args.no_increase_epochs,
        "second_stage": False,
        "var_check": args.var_check
    }

    if args.evaluate == "loso":
        # trainer_params['max_epochs'] = trainer_params['max_epochs_s1']
        # trainer_params['var_check'] = 'valid_loss'
        # trainer_params.pop('max_epochs_s1')
        # trainer_params.pop('second_stage')
        trainer = dpeeg.trainer.ClassifierTwoStage(
            **trainer_params,
            batch_size=1024
        )
        # if args.dataset != 'OpenBMI_MI':
        #     return dpeeg.exps.KFold(trainer=trainer, out_folder="out", isolate_testset=False)
        # else:
        return dpeeg.exps.LOSO_HoldOut(trainer=trainer, out_folder="out", start_subject=args.subjects[0])

    else:
        trainer = dpeeg.trainer.ClassifierTwoStage(**trainer_params)
        if args.evaluate == "cross_session":
            if args.exp == "sample":
                return dpeeg.exps.KFold(trainer=trainer, out_folder="out", isolate_testset=False, leave_size=args.leave_size)
            elif args.exp == "noise":
                return dpeeg.exps.KFold(trainer=trainer, out_folder="out", isolate_testset=False, noise_size=args.noise_size)
            else:
                return dpeeg.exps.KFold(trainer=trainer, out_folder="out", isolate_testset=False)
        else:
            if args.exp == "sample":
                return dpeeg.exps.KFold(trainer=trainer, out_folder="out", isolate_testset=False, kholdout=True, leave_size=args.leave_size)
            elif args.exp == "noise":
                return dpeeg.exps.KFold(trainer=trainer, out_folder="out", isolate_testset=False, kholdout=True, noise_size=args.noise_size)
            else:
                return dpeeg.exps.KFold(trainer=trainer, out_folder="out", isolate_testset=False, kholdout=True)


def parse_extra_args(unknown_args):
    """Parse and convert command line arguments into a dictionary with automatically detected types."""
    
    def convert_value(value):
        """Automatically convert the value to an appropriate type."""
        # Handle boolean values explicitly
        if value.lower() == "true":
            return True
        elif value.lower() == "false":
            return False
        
        # Try to convert to float first (e.g., for 0.5, 1.23)
        try:
            return float(value)
        except ValueError:
            pass  # Not a float, move to next check
        
        # Try to convert to int (e.g., for 64)
        try:
            return int(value)
        except ValueError:
            pass  # Not an int, treat as a string
        
        return value  # Return the value as is if no conversion was possible

    # Now parse the arguments
    extra_args = {}
    for arg in unknown_args:
        if '=' in arg:  # Key-value pair (e.g., --dropout=0.5)
            key, value = arg.split('=')
            extra_args[key.lstrip('--')] = convert_value(value)  # Remove the leading '--' and convert the value
        else:  # Flag argument (e.g., --dropout)
            extra_args[arg.lstrip('--')] = True  # Assign 'True' for flags

    return extra_args



# --------------------------
# Main Experiment Logic
# --------------------------

def main():
    parser = argparse.ArgumentParser(description="Run dpeeg experiment with configurable parameters.")
    
    # Define known arguments
    parser.add_argument("--model", type=str, default="OursV6", help="Model to use (e.g., OursV6, MstvNet, etc.)")
    parser.add_argument("--dataset", type=str, choices=["BCICIV2A", "BCICIV2B", "OpenBMI_MI"], default="BCICIV2A", help="Dataset to use")
    parser.add_argument("--gpu", type=int, help="GPU id to use (default: 2)", default=2)
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--subjects", type=lambda s: [int(item) for item in s.split(',')], help="Subjects to use in the dataset, comma-separated", default=[1])
    parser.add_argument("--evaluate", type=str, choices=["subject_dependent", "cross_session", "loso"], default="cross_session", help="Evaluation strategy")
    parser.add_argument("--max_epochs_s1", type=int, default=1000, help="Max epochs for stage 1")
    parser.add_argument("--no_increase_epochs", type=int, default=50, help="Epochs for no increase")
    parser.add_argument('--var_check', type=str, default="valid_loss")
    parser.add_argument('--leave_size', type=float, default=0.5)
    parser.add_argument('--noise_size', type=float, default=0.1)

    parser.add_argument("--exp", type=str, default='exp', help="Epochs for no increase")
    parser.add_argument("--mode", type=str, default='exp', help="Epochs for no increase")
    args, unknown_args = parser.parse_known_args()
    print(args)

    # Handle extra arguments (unknown ones)
    extra_args = parse_extra_args(unknown_args)

    # Merge configs from YAML and command-line arguments
    merged_config = load_and_merge_configs(args.model, args.dataset, args)
    merged_config.update(extra_args)

    # Print the final merged configuration
    print("Final config:", merged_config)

    # Set the random seed for reproducibility
    set_seed(merged_config["seed"])
    if args.evaluate == "loso":
        if args.dataset == "OpenBMI_MI":
            dataset = get_dataset(merged_config["dataset"])(subjects=list(range(1, 55)), resample=merged_config.get('resample', None),  picks=merged_config.get('picks', None))
        else:
            dataset = get_dataset(merged_config["dataset"])(subjects=list(range(1, 10)), resample=merged_config.get('resample', None),  picks=merged_config.get('picks', None))


    else:
        dataset = get_dataset(merged_config["dataset"])(subjects=merged_config["subjects"], resample=merged_config.get('resample', None),
    picks=merged_config.get('picks', None))


    # Initialize the model
    model = get_model(args.model, merged_config)

    # Set up wandb for experiment tracking
    wandb.init(project="BrainMI", config=merged_config)

    # Determine if filter bank should be used
    use_filter_bank = args.model in ["LightConvNet", "FBCNet"]

    # Create the transform pipeline
    trans = create_transform(args, use_filter_bank)

    # Create the experiment based on the evaluation strategy
    exp = create_experiment(args, model, dataset, trans)

    # Run the experiment
    result = exp.run(dataset, transforms=trans)

    # Finish the wandb run
    wandb.finish()


if __name__ == "__main__":
    main()
