import dataclasses


def enforce_dataclass_type(instance: dataclasses.dataclass) -> None:
    for field in dataclasses.fields(instance):
        setattr(instance, field.name, field.type(getattr(instance, field.name)))


def set_instance_vars(hp: dataclasses.dataclass, instance: object) -> None:
    for field in dataclasses.fields(hp):
        instance.__dict__[field.name] = getattr(hp, field.name)
