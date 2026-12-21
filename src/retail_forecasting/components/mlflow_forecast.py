"""MLflow models-from-code entry point. Loaded by MLflow with the bundled code directory."""

import mlflow


class RetailDemand(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from forecast_model import ForecastBundle

        self.bundle = ForecastBundle(context.artifacts["bundle"])

    def predict(self, context, model_input):
        return self.bundle.predict(model_input)


mlflow.models.set_model(RetailDemand())
