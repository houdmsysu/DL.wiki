Welcome to the DL wiki! 
   
# The Programming Stack/Environment
## High-Level TensorFlow APIs: Estimator (pre-made, custom)
## Mid-Level TensorFlow APIs: Layers, Datasets, Metrics
## Low-Level TensorFlow APIs: Python, C++, Java, Go
## TensorFlow Kernel: TensorFlow Distributed Execution Engine

## Program with pre-made estimator
#### Encode best practices
<p>
structure of a pre-made Estimators program:
  
(1) write one or more dataset importing functions: a dictionary with feature names and values, a tensor with label
* features: dictionary---each key is the name of a feature; each value is an array containing all of that feature's values
* label: an array containing the values of the label for every example
  
(2) define the feature columns: each tf.feature_column identifies a feature name, its type, and any input pre-processing
  
(3) instantiate the relevant pre-made Estimator with defined feature columns and various hyperparameters
  
(4) call a training, evaluation, or inference method
</p>
 
####data importing   
<pre><code>
def input_evaluation_set():
    features = {'SepalLength': np.array([6.4, 5.0]),
                'SepalWidth':  np.array([2.8, 2.3]),
                'PetalLength': np.array([5.6, 3.3]),
                'PetalWidth':  np.array([2.2, 1.0])}
    labels = np.array([2, 1])
    return features, labels
</code></pre>
   
Using TensorFlow's Dataset API is recommended. These APIs can deftly parse all sorts of data. Consist of the Dataset APIs:
  
TextLineDataset, TFRecordDataset, FixedLengthRecordDataset---inherit---Dataset---instantiate---Iterator
* Dataset: Base class containing methods to create and transform datasets. Also allows you to initialize a dataset from data in memory, or from a python generator
* TextLineDataset: Read lines from text files
* TFRecordDataset: Reads records from TFRecord files
* FixedLengthRecordDataset: Reads fixed size records from binary files.
* Iterator: Provides a way to access one data set element at a time
####feature columns definition
<pre><code>my_feature_columns = []
for key in train_x.keys():
   my_feature_columns.append(tf.feature_column.numeric_column(key=key))
</code></pre>

####instantiate estimator
<p>tf.estimator.DNNClassifier----for deep models that perform multi-class classification
   
tf.estimator.DNNLinearCombinedClassifier----for wide-n-deep models
  
tf.estimator.LinearClassifier----for classifiers based on linear models
</p>
<pre><code>
# Build 2 hidden layer DNN with 10, 10 units respectively.
classifier = tf.estimator.DNNClassifier(
    feature_columns=my_feature_columns,
    # Two hidden layers of 10 nodes each.
    hidden_units=[10, 10],
    # The model must choose between 3 classes.
    n_classes=3)
</code></pre>

####train the model
<pre><code>
# Train the Model.
classifier.train(
    input_fn=lambda:iris_data.train_input_fn(train_x, train_y, args.batch_size),
    steps=args.train_steps)
</code></pre>
####evaluate the trained model
<pre><code>
# Evaluate the model.
eval_result = classifier.evaluate(
    input_fn=lambda:iris_data.eval_input_fn(test_x, test_y, args.batch_size))

print('\nTest set accuracy: {accuracy:0.3f}\n'.format(**eval_result))
</code></pre>
The output should be 
`Test set accuracy: 0.967`

####predict with the trained model
<pre><code>
# Generate predictions from the model
expected = ['Setosa', 'Versicolor', 'Virginica']
predict_x = {
    'SepalLength': [5.1, 5.9, 6.9],
    'SepalWidth': [3.3, 3.0, 3.1],
    'PetalLength': [1.7, 4.2, 5.4],
    'PetalWidth': [0.5, 1.5, 2.1],
}

predictions = classifier.predict(
    input_fn=lambda:iris_data.eval_input_fn(predict_x,
                                            batch_size=args.batch_size))
for pred_dict, expec in zip(predictions, expected):
    template = ('\nPrediction is "{}" ({:.1f}%), expected "{}"')

    class_id = pred_dict['class_ids'][0]
    probability = pred_dict['probabilities'][class_id]

    print(template.format(iris_data.SPECIES[class_id],
                          100 * probability, expec))
</code></pre>
The output should be
`...
Prediction is "Setosa" (99.6%), expected "Setosa"

Prediction is "Versicolor" (99.8%), expected "Versicolor"

Prediction is "Virginica" (97.9%), expected "Virginica"`

PS: You can convert existing Keras models to Estimators. Doing so enables your Keras model to access Estimator's strengths, such as distributed training. For example:
<pre><code>
# Instantiate a Keras inception v3 model.
keras_inception_v3 = tf.keras.applications.inception_v3.InceptionV3(weights=None)
# Compile model with the optimizer, loss, and metrics you'd like to train with.
keras_inception_v3.compile(optimizer=tf.keras.optimizers.SGD(lr=0.0001, momentum=0.9),
                          loss='categorical_crossentropy',
                          metric='accuracy')
# Create an Estimator from the compiled Keras model. Note the initial model
# state of the keras model is preserved in the created Estimator.
est_inception_v3 = tf.keras.estimator.model_to_estimator(keras_model=keras_inception_v3)

# Treat the derived Estimator as you would with any other Estimator.
# First, recover the input name(s) of Keras model, so we can use them as the
# feature column name(s) of the Estimator input function:
keras_inception_v3.input_names  # print out: ['input_1']
# Once we have the input name(s), we can create the input function, for example,
# for input(s) in the format of numpy ndarray:
train_input_fn = tf.estimator.inputs.numpy_input_fn(
    x={"input_1": train_data},
    y=train_labels,
    num_epochs=1,
    shuffle=False)
# To train, we call Estimator's train function:
est_inception_v3.train(input_fn=train_input_fn, steps=2000)
</code></pre>

##Dataset
tf.data.Dataset represents a sequence of elements, in which each element contains one or more Tensor objects.
  
Two distinct ways to create a dataset:
*creating a source(e.g. Dataset.from_tensor_slices()) constructs a dataset from one or more tf.Tensor objects.
*applying a transformation(e.g. Dataset.batch()) constructs a dataset from one or more tf.data.Dataset
*tf.data.Iterator provides the main way to extract elements from a dataset. The operation returned by Iterator.get_next() yields the next element of a Dataset when executed, and typically acts as the interface between input pipeline code and your model. one_shot once in a program, Iterator.Initializer multiple times in a program


