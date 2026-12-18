# BatchFitter UML (current code)

```mermaid
classDiagram
    direction TB

    namespace View {
        class MainPage {
            <<main.html>>
            +refreshSavedFiles()
            +fitAndShow(url, body)
            +onFileSelected(event)
            +onLoadSavedClicked()
        }
    }

    namespace Controller {
        class RunModel {
            <<run_model.py>>
            +create_app() Flask
            +main() GET /
            +load_data() POST /load_data
            +files() GET /files
            +load_file(file_hash) POST /load_file/hash
            +deploy() POST /deploy
            +find_function(data, functions, threshold) list~AbstractFunction~
            +fit_function(data, functions) AbstractFunction
        }
    }

    namespace Model_DataInput_Readers {
        class AbstractReader {
            <<abstract>>
            +read_data(source)* AbstractData
        }
        class ReadPandas {
            +read_data(source) PandasData
            +read_csv(source) PandasData
        }
    }

    namespace Model_DataInput_Data {
        class AbstractData {
            <<abstract>>
            +x* ndarray
            +y* ndarray
            +x_label* str
            +y_label* str
            +check_data() None
        }
        class PandasData {
            -_df DataFrame
            +data DataFrame
            +x ndarray
            +y ndarray
            +x_label str
            +y_label str
            +PandasData(dataframe)
        }
    }

    namespace Model_Functions {
        class AbstractFunction {
            <<abstract>>
            +equation str
            +parameter_names tuple
            +variables dict~str, float~
            +formula(x, *params)* ndarray
            +guess_parameters(data)* dict~str, float~
            +evaluate(x) ndarray
            +guess_fit(data) float
            +fit(data) dict~str, float~
        }
        class Linear {
            +formula(x, slope, intercept) ndarray
            +guess_parameters(data) dict~str, float~
        }
        class Gaussian {
            +formula(x, amplitude, center, sigma) ndarray
            +guess_parameters(data) dict~str, float~
        }
    }

    namespace Model_Model {
        class Model {
            +data AbstractData
            +function AbstractFunction
            +report Report
            +Model(data, function)
            +aic() float
            +nrmse() float
            +display(title) plotly.Figure
        }
        class Report {
            +name str
            +equation str
            +parameters dict~str, float~
            +aic float
            +nrmse float
            +display() list
        }
    }

    namespace Model_Database {
        class Database {
            +path
            +Database(path)
            +connect() Connection
            +save_file(name, data) str
            +save_model(file_hash, report) None
            +list_files() list~tuple~
            +load_file(file_hash) tuple~str, PandasData~
        }
    }

    namespace Model_DataInput {
        class DataError {
            <<exception>>
        }
    }

    AbstractReader <|-- ReadPandas
    AbstractData <|-- PandasData
    ValueError <|-- DataError
    AbstractFunction <|-- Linear
    AbstractFunction <|-- Gaussian
    AbstractFunction ..> AbstractData : fits

    MainPage ..> RunModel : POST file to /load_data or hash to /load_file, gets figure and report
    RunModel ..> MainPage : renders
    RunModel ..> ReadPandas : uses
    RunModel ..> Model : creates
    RunModel ..> Database : seeds examples, saves and loads files, saves reports
    Database ..> PandasData : loads saved files as
    Database ..> AbstractData : hashes
    Database ..> Report : saves as JSON
    Model o-- AbstractData
    Model o-- AbstractFunction
    Model *-- Report
    RunModel ..> AbstractFunction : find_function scores, fit_function fits
    ReadPandas ..> PandasData : creates
    AbstractReader ..> AbstractData : returns
    AbstractData ..> DataError : raises
    PandasData ..> DataError : raises
    ReadPandas ..> DataError : raises
```

## Database tables

```mermaid
erDiagram
    file ||--o{ model : has
    file {
        TEXT hash PK "SHA-256 of the x and y values"
        TEXT name
        TEXT x_label
        TEXT y_label
        TEXT x "JSON list of x values"
        TEXT y "JSON list of y values"
    }
    model {
        INTEGER id PK
        TEXT file_hash FK
        TEXT report "JSON copy of Report"
    }
```

Notes
- A model with the same file, function and parameters as a saved one is not saved again.
- `*` marks abstract members.
- `AbstractData.check_data` enforces data requirements R1, R3, R4 and R5; `PandasData` checks R2 (2 columns) and calls `check_data` when it is created.
- /load_data reads the file, calls find_function then fit_function, builds a Model from the best fit and returns Model.display() as Plotly JSON plus the Report.display() rows; the page only shows them.
- Model creates its Report.
- create_app saves every CSV in `examples/` to the database, so they show in the page's saved-file list.
- /load_file loads a saved file's data and fits it the same way /load_data fits an upload.
- /deploy (called by GitHub Actions after the tests pass) checks the X-Deploy-Token header against the DEPLOY_TOKEN environment variable, runs git pull, then touches the WSGI_FILE so PythonAnywhere reloads the app.
