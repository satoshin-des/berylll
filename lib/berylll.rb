# frozen_string_literal: true

require_relative "berylll/version"
require_relative "berylll/basis"

module Berylll
  class Error < StandardError; end
  # Your code goes here...
  
  def self.basis(*rows)
    Basis.new(rows)
  end
end
